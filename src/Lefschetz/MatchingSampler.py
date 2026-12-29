"""Learnable distribution over Morse matchings, one rooted spanning forest per level (notes, Section 2.3)."""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Literal, NamedTuple, Union

import torch
from torch import Tensor

from .MorseMatching import MorseMatching, used_links
from .MuLefschetzComplex import MuLefschetzComplex
from .OneSample import OneSampleMode, score_difference
from .PairingGraph import PairingGraph, PairingRule, canonical_rule
from .ScoreReplay import ConditionalScoreState

Scores = Union[
    Mapping[int, tuple[Tensor, Tensor]],
    Callable[[int, PairingGraph], tuple[Tensor, Tensor]],
]

# Score-only requests never expose their surrogate as a normalized likelihood.
ProbabilityRequest = Union[bool, OneSampleMode, Literal["rloo", "rloo_entropy"]]


class _RepeatedTop(NamedTuple):
    graph: PairingGraph    # copy-major indexing for the independent draws
    node_score: Tensor     # scored on the original batch
    link_score: Tensor
    copies: int


class MatchingSampler:
    """Draws Morse matchings from the forest distribution of Section 2.3, or their MAP.

    Level k has a root score a(x) for each node and a link score b(sigma) for each link of Gamma_{k-1}:

        P(F) = exp(sum of a over roots + sum of b over links of F) / det M,
        M = diag(e^a + ground weights) + Laplacian of the interior links weighted by e^b.

    Scores are conditioned first. The shift changes nothing; the clamps act only where they bind:
        - shift: subtract each graph's largest root score. P(F) is unchanged, since every forest
          on n nodes has exactly n factors (one root or parent link per node).
        - span:  then a >= -span, so root weights lie in [e^-span, 1].
        - gap:   b(sigma) <= a(x) + gap at both ends. A walk then stops at each visit with
          probability >= 1 / (1 + deg(x) e^gap), which bounds the cycle-popping rounds and the
          condition number of the Jacobi-scaled M by 1 + 2 deg_max e^gap.

    Sampling: Wilson's cycle popping, in parallel. Every node draws an arrow (root, ground or a
    neighbour); all nodes on cycles redraw until no cycle is left. Exact [Propp & Wilson 1998].
    Completed graphs remain fixed. Compact when enough nodes have finished to justify
    rebuilding the index arrays. With the optional fallback, stragglers are redrawn by
    the spanning-tree chain rule, one step per edge of the largest straggler.
    MAP: maximum spanning tree of Gamma_{k-1} plus a super-root (Boruvka), oriented towards the
    super-root.
    Full probabilities use K = M^-1. Independent interior-link components can be
    factored in dense batches grouped by size. The log determinant comes from Cholesky, and marginals and routing use entries of K.
    Ungated RLOO can request just the score term. Later conditional levels save Cholesky
    factors for the log determinant's backward.
    Paired rb/mc sampling uses only cycle popping, never the dense fallback. Both
    draws share the same conditioned scores, but only the main draw updates availability.

    The popping loop reads one graph activity mask per check, plus a single variable-size
    selection per compaction. Checks start after first_check rounds without fallback,
    or one round with fallback. The interval then doubles up to check_every.

    To draw S samples per complex (e.g. for RLOO), batch S copies of it: samples are independent
    across graphs.

    Args:
        gap:  b - a <= gap at both ends of every link (None: no cap). Sets the tradeoff between how
              strongly links can beat roots and sampling cost.
        span: a >= max a - span within each graph (None: no floor).
        preserve_margin: lift coupled link scores by the change in the smaller root
            score when span binds. Used with the two-sided scorer.
        rule: pairing rule of PairingGraph.build.
        dtype: precision of the linear algebra and of the Gumbel keys (float64 keeps K accurate
              under TF32 and when gap is large).
        check_every: most popping rounds between host checks.
        fallback: cost of a chain-rule step relative to a popping round (kernel launches on GPU:
              about 22 against 26). Stragglers switch once rounds >= fallback * edges of the largest
              one (0: after one round; None: never). Speed only; exact either way.
        fallback_max_nodes: stragglers larger than this keep popping (dense blocks grow as n^2).
        max_rounds: safety limit for cycle popping.
        first_check: first check interval for pure cycle popping, capped by check_every.
        compact_threshold: compact when at most this fraction of the current nodes
            remain in busy graphs. 0 disables compaction, 1 compacts on any shrink.
        block_layout: "component" splits all disconnected pairing graphs, "graph" uses
            graph blocks. "auto" checks intermediate ranks and batches whose largest
            active graph has at least 64 nodes. Singleton blocks use scalar arithmetic.
    """

    __slots__ = ("gap", "span", "rule", "dtype", "check_every", "fallback", "fallback_max_nodes", "max_rounds",
                 "block_layout", "first_check", "compact_threshold", "preserve_margin")

    def __init__(
        self,
        gap: float | None = 4.0,
        span: float | None = 30.0,
        rule: PairingRule = "mu",
        dtype: torch.dtype = torch.float64,
        check_every: int = 8,
        fallback: float | None = 0.85,
        fallback_max_nodes: int = 256,
        max_rounds: int = 100_000,
        block_layout: Literal["auto", "component", "graph"] = "auto",
        first_check: int = 4,
        compact_threshold: float = 0.5,
        preserve_margin: bool = False,
    ) -> None:
        if block_layout not in ("auto", "component", "graph"):
            raise ValueError(f"unknown block_layout {block_layout!r}")
        self.block_layout = block_layout
        self.gap = gap
        self.span = span
        self.preserve_margin = preserve_margin
        self.rule = canonical_rule(rule)
        self.dtype = dtype
        self.check_every = int(check_every)
        self.fallback = fallback
        self.fallback_max_nodes = int(fallback_max_nodes)
        self.max_rounds = int(max_rounds)
        self.first_check = int(first_check)
        self.compact_threshold = float(compact_threshold)
        if min(self.check_every, self.first_check, self.max_rounds) < 1:
            raise ValueError("check_every, first_check and max_rounds must be positive")
        if not 0 <= self.compact_threshold <= 1:
            raise ValueError("compact_threshold must lie in [0, 1]")

    def __repr__(self) -> str:
        return (f"MatchingSampler(gap={self.gap}, span={self.span}, rule={self.rule!r}, dtype={self.dtype}, "
                f"check_every={self.check_every}, first_check={self.first_check}, "
                f"compact_threshold={self.compact_threshold}, fallback={self.fallback}, block_layout={self.block_layout!r})")

    def repeat_top(self, cx: MuLefschetzComplex, scores: Callable[[int, PairingGraph], tuple[Tensor, Tensor]],
                   copies: int) -> _RepeatedTop:
        """Prepare the unconditional top level before the first pooling layer branches into copies."""
        graph = PairingGraph.build(cx, cx.dim, rule=self.rule)
        a, b = scores(cx.dim, graph)
        return _RepeatedTop(graph.repeat(cx, copies), a, b, copies)

    def __call__(
        self,
        cx: MuLefschetzComplex,
        scores: Scores,
        mode: Literal["sample", "map"] = "sample",
        probabilities: ProbabilityRequest = True,
        generator: torch.Generator | None = None,
        *,
        _top: _RepeatedTop | None = None,
        capture_replay: bool = False,
    ) -> MatchingSample:
        """Draw one matching per graph of the batch, top-down from level d to level 1.

        scores: either a mapping k -> (a, b), with a of shape (n_{node dim},) over node
            cells and b of shape (n_{link dim},) over link cells; or a callable
            (k, graph) -> (a over node cells, b over graph.links). Use the callable when link
            scores depend on the link's ends in Gamma_{k-1}, which depend on the higher levels.
        mode: "sample" (exact sample) or "map" (most probable forest at each level, given the
            ones above).
        probabilities: True gives exact likelihoods, entropy, marginals and routing. False
            only draws the matching. "rloo" returns the terms needed for ungated REINFORCE.
            "rloo_entropy" also reports detached, exact conditional entropies.
            "rb" and "mc" draw an auxiliary forest at each main history, returning
            score_delta with auxiliary roots marginalized or sampled, respectively.
        capture_replay records the conditioned score state at each nonempty main-history level.
        """
        if capture_replay and _top is not None:
            raise ValueError("score replay requires a single trajectory")
        if mode not in ("sample", "map"):
            raise ValueError(f"unknown mode {mode!r}")
        if probabilities in ("rb", "mc") and (mode != "sample" or _top is not None):
            raise ValueError("rb and mc require one sampled main trajectory")
        if probabilities not in (True, False, "rloo", "rloo_entropy", "rb", "mc"):
            raise ValueError(f"unknown probability request {probabilities!r}")
        graphs, parents, levels = {}, {}, {}
        trees, used = {}, {}
        available = None
        for k in range(cx.dim, 0, -1):
            if _top is not None and k == cx.dim:
                graph, node_score, link_score, shared_copies = _top
            else:
                shared_copies = 1
                graph = PairingGraph.build(cx, k, available, self.rule)
                if callable(scores):
                    node_score, link_score = scores(k, graph)
                else:
                    node_score, cell_score = scores[k]
                    link_score = cell_score[graph.links]
            level = self.level(cx, graph, node_score, link_score, mode, probabilities, generator,
                               _shared_copies=shared_copies, _trees=trees, capture_replay=capture_replay)
            graphs[k], parents[k], levels[k] = graph, level.parent, level
            if k >= 2:
                used[k] = used_links(graph, level.parent, cx.num_cells[k - 1])
                available = ~used[k]
        matching = MorseMatching(cx, graphs, parents, _trees_by_level=trees, _used=used)
        if not probabilities:
            return MatchingSample(matching, levels, None, None, None)

        def total(values):
            return torch.stack(values).sum(0) if values else torch.zeros(cx.num_graphs, device=cx.device)

        if probabilities in ("rb", "mc"):
            return MatchingSample(matching, levels, None, None, None,
                                  score_delta=total([lv.score_delta for lv in levels.values()]))
        entropy = None if probabilities == "rloo" else total([lv.entropy for lv in levels.values()])
        if probabilities in ("rloo", "rloo_entropy"):
            term = total([lv.selected_score if lv.selected_score is not None else lv.log_prob for lv in levels.values()])
            # Only a shared top score omits log Z. Keep it out of the public log_prob field.
            copies = _top.copies if _top is not None and _top.copies > 1 else None
            return MatchingSample(matching, levels, term if copies is None else None, entropy, None,
                                  rloo_score=term, rloo_copies=copies)
        log_prob = total([lv.log_prob for lv in levels.values()])
        log_routing = {j: log_prob.new_zeros(n) for j, n in enumerate(cx.num_cells)}
        for lv in levels.values():
            g = lv.graph
            log_routing[g.node_dim] = log_routing[g.node_dim].index_add(0, lv.node_cell, lv.log_q_node)
            log_routing[g.link_dim] = log_routing[g.link_dim].index_add(0, g.links, lv.log_q_link)
        return MatchingSample(matching, levels, log_prob, entropy, log_routing)

    def level(
        self,
        cx: MuLefschetzComplex,
        graph: PairingGraph,
        node_score: Tensor,
        link_score: Tensor,
        mode: Literal["sample", "map"] = "sample",
        probabilities: ProbabilityRequest = True,
        generator: torch.Generator | None = None,
        *,
        _shared_copies: int = 1,
        _trees: dict[int, tuple[Tensor, Tensor]] | None = None,
        capture_replay: bool = False,
    ) -> ForestLevel:
        """One level with scores over node cells and graph.links.

        Internally, the repeated first level supplies scores over the original batch.
        """
        if capture_replay and _shared_copies != 1:
            raise ValueError("score replay requires a single trajectory")
        g, device, B = graph, cx.device, cx.num_graphs
        paired = probabilities in ("rb", "mc")
        if paired and (mode != "sample" or _shared_copies != 1):
            raise ValueError("rb and mc require one sampled main trajectory")
        mask = g.node_mask
        cell_graph = cx.graph[g.node_dim]
        count = torch.zeros(B, dtype=torch.long, device=device).index_add_(0, cell_graph, mask.long())
        use_fallback = not paired and mode == "sample" and self.fallback is not None
        if use_fallback:
            link_count = torch.bincount(cx.graph[g.link_dim][g.links], minlength=B)
            host, host_links = torch.stack([count, link_count]).cpu()
        else:
            host = count.cpu()
        N = int(host.sum())
        n_max = int(host.max()) if B > 0 else 0
        if N == 0:
            parent = cell_graph.new_full((g.num_nodes,), -1)
            return ForestLevel.empty(g, parent, count, node_score.dtype, probabilities, _shared_copies)

        # compact node numbering: nodes in increasing cell order, hence grouped by graph
        nodes = torch.arange(N, device=device)
        L = g.num_links
        inter = g.ends[:, 1] >= 0
        if N == g.num_nodes:  # always true at the primal and top levels
            node_cell, node_graph = nodes, cell_graph
            e0, e1 = g.ends.unbind(1)
        else:
            compact = torch.where(mask, mask.cumsum(0) - 1, N)
            node_cell = nodes.new_empty(N + 1)
            node_cell.scatter_(0, compact, torch.arange(g.num_nodes, device=device))
            node_cell = node_cell[:N]
            node_graph = cell_graph[node_cell]
            e0 = compact[g.ends[:, 0]]
            e1 = compact[g.ends[:, 1].clamp(min=0)]
        e1 = torch.where(inter, e1, N)  # N stands for the ground
        e1s = torch.where(inter, e1, e0)  # a safe index for gathers

        # Only the explicitly repeated top level has identical scores and topology.
        # Elsewhere each draw has its own availability mask and conditional law.
        S = _shared_copies
        n, l, batch = N // S, L // S, B // S
        base_graph, x, y, interior = node_graph[:n], e0[:l], e1s[:l], inter[:l]
        a, b = self._condition(node_score[node_cell[:n]], link_score, base_graph, x, y, batch)
        draw_a, draw_b = _repeat(a, S), _repeat(b, S)

        # options: node x picks its root option (x), or one of its links: N + l from end 0, N + L + l from end 1
        links = torch.arange(L, device=device)
        opt_target = torch.cat([nodes, e1, e0])
        opt_link = torch.cat([torch.full((N,), -1, dtype=torch.long, device=device), links, links])
        logw = torch.cat([draw_a, draw_b, torch.where(inter, draw_b, float("-inf"))])
        split = self.block_layout == "component" or (
            self.block_layout == "auto" and (1 < g.level < cx.dim or n_max >= 64)
        )
        auxiliary = None
        if mode == "sample":
            opt_node = torch.cat([nodes, e0, torch.where(inter, e1, N)])  # N: dump slot
            if paired:
                choice, auxiliary, rounds = self._paired_draw(
                    opt_node, logw.detach(), opt_target, node_graph, host, n_max, generator)
            else:
                fallback = (host + host_links, draw_a.detach(), draw_b.detach(), e0, e1, inter, split) if use_fallback else None
                choice, rounds = self._sample(opt_node, logw.detach(), opt_target, node_graph, host, n_max,
                                              generator, fallback)
        else:
            choice, rounds = self._map(draw_a.detach(), draw_b.detach(), e0, e1, N, L, n_max), 0

        link_of = opt_link[choice]
        if N == g.num_nodes:
            parent = link_of
        else:
            parent = link_of.new_full((g.num_nodes,), -1)
            parent[node_cell] = link_of
        # Only main arrows need orientations. MC uses auxiliary choices directly.
        flip = None
        if _trees is not None and L:
            # A unit pivot reverses the basis for equal endpoint signs.
            # The fictitious endpoint of a ground link has sign zero.
            left, right = g.signs(cx).unbind(1)
            flip = (link_of >= 0) & (left == right)[link_of.clamp_min(0)]
        if L:
            aux_step = opt_target[auxiliary] if probabilities == "rb" else None
            root, flip, aux_root = _follow(opt_target[choice], n_max, flip, aux_step)
            if _trees is not None:
                _trees[g.level] = _cell_trees(g, node_cell, root, flip)
        else:
            root = nodes
            aux_root = nodes if probabilities == "rb" else None

        level = ForestLevel(g, parent, node_cell, root, rounds, count)
        blocks = None
        if capture_replay:
            # The exact main-history state, before any probability-path early exit.
            # Paired rb/mc shares these scores with the auxiliary draw but only
            # the main forest determines the next level's topology.
            blocks = _Blocks.for_links(count[:batch], host[:batch], base_graph, x, y, split)
            level.conditional_scores = ConditionalScoreState(
                g, node_cell, base_graph, x, y, interior, batch, blocks, a.detach(), b.detach())
        if paired:
            level.score_delta = score_difference(logw, choice, auxiliary, aux_root, node_graph, B).to(node_score.dtype)
            return level
        if not probabilities:
            return level

        out = node_score.dtype
        selected = _per_graph(logw[choice], node_graph, B)
        score_only = probabilities in ("rloo", "rloo_entropy")
        omit_normalizer = score_only and S > 1
        if omit_normalizer:
            # RLOO advantages sum to zero over this group of S copies, graph by graph.
            level.selected_score = selected.to(out)
            if probabilities == "rloo":
                return level

        if blocks is None:
            blocks = _Blocks.for_links(count[:batch], host[:batch], base_graph, x, y, split)
        if omit_normalizer:  # the shared matrix is only needed for a detached diagnostic
            a, b = a.detach(), b.detach()
        wa, wb = a.exp(), b.exp()
        M = blocks.matrix(wa, wb, x, y, interior)
        if probabilities == "rloo":
            logdet = _LogDet.apply(M, blocks.graph_buckets, batch)
            level.log_prob = (selected - logdet).to(out)
            return level

        K, logdet = _Kernel.apply(M, blocks.graph_buckets, batch)
        if not omit_normalizer:
            level.log_prob = (selected - _repeat(logdet, S)).to(out)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not score_only):
            kxx = K[blocks.diag]
            root_prob = wa * kxx
            k00, k11 = kxx[x], kxx[y]
            k01 = K[blocks.row[x] + blocks.local[y]]
            dx, dy = k00 - k01, k11 - k01
            link_prob = wb * torch.where(interior, k00 + k11 - 2 * k01, k00)
            safe_b = torch.where(link_prob > 0, b, 0.0)  # avoids 0 * -inf
            entropy = logdet - _per_graph(a * root_prob, base_graph, batch)
            entropy = entropy - _per_graph(safe_b * link_prob, base_graph[x], batch)
            level.entropy = _repeat(entropy.to(out), S)
        if score_only:
            return level

        level.expected_roots = _repeat(_per_graph(root_prob, base_graph, batch).to(out), S)
        level.root_prob = _repeat(root_prob.to(out), S)
        level.link_prob = _repeat(link_prob.to(out), S)

        # Index one kernel per original graph. Roots and used links depend on the draw.
        # Root indices are global on the repeated batch; N is the ground sentinel.
        offset = torch.arange(S, device=device)[:, None] * n
        roots = root.view(S, n)
        grounded = roots == N
        r = torch.where(grounded, nodes[:n], roots - offset)
        q_node = wa[r] * K[blocks.row + blocks.local[r]]
        A = None if g.primal else blocks.absorption(K, wb, x, ~interior)
        if A is not None:
            q_node = torch.where(grounded, A[blocks.vpos], q_node)

        # An unused link has probability 1 - P(used). A used link routes to its
        # sampled root or the ground; both endpoint indices live in the shared block.
        child = torch.full((L + 1,), N, dtype=torch.long, device=device)
        child = child.scatter_(0, torch.where(link_of >= 0, link_of, L), nodes)[:L]
        tree_root = root[torch.where(child < N, child, e0)].view(S, l)
        used = (child < N).view(S, l)
        in_tree = used & (tree_root < N)
        rs = torch.where(in_tree, tree_root - offset, x)
        q_used = wb * wa[rs] * (K[blocks.row[y] + blocks.local[rs]] * dx + K[blocks.row[x] + blocks.local[rs]] * dy)
        if A is not None:
            ax, ay = A[blocks.vpos[x]], A[blocks.vpos[y]]
            q_used = torch.where(in_tree, q_used, wb * (ay * dx + ax * dy))
        q_used = torch.where(interior, q_used, link_prob)
        q_link = torch.where(used, q_used, 1 - link_prob)
        tiny = torch.finfo(self.dtype).tiny
        level.log_q_node = q_node.flatten().clamp(min=tiny).log().to(out)
        level.log_q_link = q_link.flatten().clamp(min=tiny).log().to(out)
        return level

    def _condition(self, a: Tensor, b: Tensor, node_graph: Tensor, e0: Tensor, e1s: Tensor, B: int):
        a, b = a.to(self.dtype), b.to(self.dtype)
        # not detached: once the floor binds, a floored score is (max a) - span and depends on the top score
        shift = torch.full((B,), float("-inf"), dtype=self.dtype, device=a.device)
        shift = shift.scatter_reduce(0, node_graph, a, "amax")
        a = a - shift[node_graph]
        if self.span is not None:
            floored = a.clamp(min=-self.span)
            if self.preserve_margin:
                # Otherwise flooring a root would silently lower the effective
                # margin. Ground links use e1s == e0, so the same rule applies.
                lift = floored - a
                b = b + torch.maximum(lift[e0], lift[e1s])
            a = floored
        b = b - shift[node_graph[e0]]
        if self.gap is not None:
            b = torch.minimum(b, torch.minimum(a[e0], a[e1s]) + self.gap)
        return a, b

    @torch.no_grad()
    def _paired_draw(self, node, logw, target, node_graph, host, n_max, generator):
        """Pop both draws in one batch with disjoint nodes and independent random choices.

        Only compact option arrays are doubled. The outside and dump sentinels
        move from n to 2*n. Neither draw uses the dense chain-rule fallback.
        """
        n, options = node_graph.numel(), logw.numel()
        if options == n:  # isolated vertices only
            nodes = torch.arange(n, device=node.device)
            return nodes, nodes, 0

        def double_index(index):
            return torch.cat([torch.where(index == n, 2 * n, index), index + n])

        targets = double_index(target)
        graph_ids = torch.cat([node_graph, node_graph + host.numel()])
        both, rounds = self._sample(double_index(node), logw.repeat(2), targets,
                                    graph_ids, host.repeat(2), n_max, generator)
        return both[:n], both[n:] - options, rounds

    def _sample(self, opt_node, logw, opt_target, node_graph, host, n_max: int, generator, fallback=None):
        """Parallel cycle popping with an optional chain-rule fallback for stragglers.

        A node lies on a cycle iff it is in the image of step^(2^s) for 2^s > n_max and is not a
        root. The extra node is the ground. Only cycle nodes change their choices,
        so checking less frequently leaves a finished forest unchanged. The optional
        chain-rule switch still depends only on the cycles popped [Wilson 1996].
        """
        device = opt_node.device
        N, B = node_graph.numel(), host.numel()
        node, w, target, n = opt_node, logw, opt_target, N
        busy = torch.empty(B + 1, dtype=torch.bool, device=device)
        rounds = 0
        period = 1 if fallback is not None else min(self.first_check, self.check_every)

        while True:  # initialise scratch only when the working set changes
            local = torch.arange(n, device=device)
            graph = node_graph[sub_nodes] if n < N else node_graph
            step = target.new_full((n + 1,), n)
            on_cycle = torch.empty(n + 1, dtype=torch.bool, device=device)
            draw = _ArrowDraw(node, w, n, generator)
            if n == N:
                sub_nodes, sub_opts = local, draw.ids
                choice = sub_choice = draw().clone()
            # Bound path lengths over ALL resident graphs. A finished graph can
            # have a longer path than any graph still popping.
            steps = max(1, n_max.bit_length())
            while True:
                period = min(period, self.max_rounds - rounds)
                for _ in range(period):
                    torch.index_select(target, 0, sub_choice, out=step[:n])
                    end = step
                    for _ in range(steps):
                        end = torch.index_select(end, 0, end)
                    on_cycle.zero_().index_fill_(0, end, True)
                    popped = on_cycle[:n] & (step[:n] != local)
                    torch.where(popped, draw(), sub_choice, out=sub_choice)
                rounds += period
                busy.zero_().index_fill_(0, torch.where(popped, graph, B), True)
                # Keep the device mask for compaction, avoiding a host-to-device copy.
                active = busy[:B].cpu()
                sizes = host[active]
                if not sizes.numel():
                    break
                if rounds >= self.max_rounds:
                    raise RuntimeError(f"cycle popping did not finish in {rounds} rounds; lower `gap`")
                period = min(2 * period, self.check_every)
                switch = False
                if fallback is not None:
                    due = math.ceil(self.fallback * int(fallback[0][active].max()))
                    switch = rounds >= due and int(sizes.max()) <= self.fallback_max_nodes
                    if switch:
                        break
                    if rounds < due:
                        period = min(period, due - rounds)
                remaining = int(sizes.sum())
                if remaining < n and remaining <= n * self.compact_threshold:
                    break

            # Until the first compaction, sub_choice already aliases choice.
            if n < N:
                choice[sub_nodes] = sub_opts[sub_choice]
            if not sizes.numel():
                return choice, rounds
            if switch:
                _, a, b, e0, e1, inter, split = fallback
                nodes_s, options = self._chain_rule(
                    a, b, e0, e1, inter, node_graph, host, active, N, generator, split)
                choice[nodes_s] = options
                return choice, rounds

            rows, opts, node, target, sub_choice = _compact_options(
                busy[graph], remaining, node, target, sub_choice)
            sub_nodes, sub_opts, w = sub_nodes[rows], sub_opts[opts], w[opts]
            n, n_max = remaining, int(sizes.max())

    def _chain_rule(self, a, b, e0, e1, inter, node_graph, host, busy, N: int, generator, split):
        """Exact forests of the `busy` graphs, drawn edge by edge.

        A rooted spanning forest is a spanning tree of Gamma_{k-1} plus a super-root (root edges
        weighted e^a). Draw the tree's edges in turn: P(e | earlier draws) = w_e b_e^T K b_e, the
        weighted effective resistance after contracting the kept edges and deleting the others.
        Update K by rank one: K - (Kb)(Kb)^T / R to contract, K + w (Kb)(Kb)^T / (1 - w R) to
        delete. The tree is then oriented towards the super-root.

        Returns (nodes, options): the busy graphs' nodes and their chosen options.
        """
        device, dtype = a.device, a.dtype
        L = e0.shape[0]
        busy_dev = busy.to(device)
        keep_node = busy_dev[node_graph]
        nodes_s = keep_node.nonzero().squeeze(1)
        links_s = keep_node[e0].nonzero().squeeze(1)
        Ns, Ls = nodes_s.shape[0], links_s.shape[0]
        remap = torch.full((N + 1,), -1, dtype=torch.long, device=device)
        remap[nodes_s] = torch.arange(Ns, device=device)
        remap[N] = Ns
        f0, f1, inter_s = remap[e0[links_s]], remap[e1[links_s]], inter[links_s]
        graph_s = (torch.cumsum(busy_dev.long(), 0) - 1)[node_graph[nodes_s]]
        host_s = host[busy]
        count_s = host_s.to(device)
        end_s = torch.where(inter_s, f1, f0)
        blocks = _Blocks.for_links(count_s, host_s, graph_s, f0, end_s, split)
        a_s, b_s = a[nodes_s], b[links_s]
        M = blocks.matrix(a_s.exp(), b_s.exp(), f0, end_s, inter_s)
        K = torch.zeros_like(M)
        for s, n, m0, _, _, _ in blocks.buckets:
            matrix = M[m0:m0 + n * s * s].view(n, s, s)
            inverse = K[m0:m0 + n * s * s].view_as(matrix)
            if s == 1:
                torch.reciprocal(matrix, out=inverse)
            else:
                chol, _ = torch.linalg.cholesky_ex(matrix)
                torch.cholesky_inverse(chol, out=inverse)
        # edges: root edges (x, super-root) first, then links; position of each edge within its graph
        E = Ns + Ls
        u = torch.cat([torch.arange(Ns, device=device), f0])
        v = torch.cat([torch.full((Ns,), Ns, dtype=torch.long, device=device), f1])
        weight = torch.cat([a_s, b_s]).exp()
        lu = blocks.local[u]
        lv = torch.where(v < Ns, blocks.local[v.clamp(max=max(Ns - 1, 0))], -1)
        # Generate uniforms in the original per-graph edge order so changing the
        # matrix layout preserves the random stream. Conditioning within each
        # independent component follows the same root-then-link order.
        uniforms = _chain_uniforms(graph_s, graph_s[f0], count_s, host_s, weight, generator) if blocks.split else None
        link_block = blocks.group[f0]
        link_count = torch.bincount(link_block, minlength=blocks.count.numel())
        link_rank = _local_ranks(link_block, link_count, ordered=not blocks.split)
        rank = torch.cat([blocks.local, blocks.count[link_block] + link_rank])
        edge_block = torch.cat([blocks.group, link_block])
        block_edges = (blocks.count + link_count).cpu()
        chosen = torch.zeros(E + 1, dtype=torch.bool, device=device)
        for s, n, m0, _, members, _ in blocks.buckets:
            e_max = int(block_edges[members.cpu()].max())
            slot = torch.full((blocks.count.numel(),), -1, dtype=torch.long, device=device)
            slot[members] = torch.arange(n, device=device)
            mine = slot[edge_block] >= 0
            table = torch.full((n * e_max + 1,), -1, dtype=torch.long, device=device)
            table[torch.where(mine, slot[edge_block] * e_max + rank, n * e_max)] = torch.arange(E, device=device)
            table = table[:-1].view(n, e_max)
            real = table >= 0
            e = table.clamp(min=0)
            # index s is the super-root: a zero row and column, so b = e_u - e_s needs no special case;
            # missing edges are (0, s) with weight 0, hence never kept and a zero update
            U = torch.where(real, lu[e], 0).T.contiguous()
            V = torch.where(real & (lv[e] >= 0), lv[e], s).T.contiguous()
            W = torch.where(real, weight[e], 0.0).T.contiguous()
            Kp = torch.zeros(n, s + 1, s + 1, dtype=dtype, device=device)
            Kp[:, :s, :s] = K[m0:m0 + n * s * s].view(n, s, s)
            rows = torch.arange(n, device=device)
            kept_all = torch.empty(e_max, n, dtype=torch.bool, device=device)
            if uniforms is None:
                noise = torch.rand(e_max, n, dtype=dtype, device=device, generator=generator)
            else:
                noise = uniforms[e].T
            for t in range(e_max):
                iu, iv, w = U[t], V[t], W[t]
                kb = Kp[rows, :, iu] - Kp[rows, :, iv]
                R = kb[rows, iu] - kb[rows, iv]
                p = (w * R).clamp_(0.0, 1.0)
                kept = noise[t] < torch.where(p > 1e-12, p, 0.0)  # an edge closing a cycle has R = 0 up to rounding
                coef = torch.where(kept, -1.0 / R, w / (1.0 - w * R))
                Kp.baddbmm_(kb.unsqueeze(2), (coef.unsqueeze(1) * kb).unsqueeze(1))
                kept_all[t] = kept
            chosen[torch.where(kept_all.T & real, table, E)] = True
        choice_s = self._orient(u, v, chosen[:E], Ns, Ls, int(host_s.max()))
        options = torch.cat([nodes_s, N + links_s, N + L + links_s])[choice_s]
        return nodes_s, options

    def _map(self, a: Tensor, b: Tensor, e0: Tensor, e1: Tensor, N: int, L: int, n_max: int) -> Tensor:
        """Edges of Gamma_{k-1} plus a super-root N: root edges (x, N) weighted a(x), links (x, y or N) weighted b."""
        device = a.device
        u = torch.cat([torch.arange(N, device=device), e0])
        v = torch.cat([torch.full((N,), N, dtype=torch.long, device=device), e1])
        chosen = _boruvka(u, v, torch.cat([a, b]), N, n_max)
        return self._orient(u, v, chosen, N, L, n_max)

    def _orient(self, u: Tensor, v: Tensor, chosen: Tensor, N: int, L: int, n_max: int) -> Tensor:
        """Breadth-first from the super-root: each newly reached node takes the edge it was reached by.
        Edge e = (u, v) gives option e when u is the child, option e + L when v is."""
        device = u.device
        E = u.shape[0]
        visited = torch.zeros(N + 2, dtype=torch.bool, device=device)
        visited[N] = True
        choice = torch.zeros(N + 2, dtype=torch.long, device=device)
        as_u = torch.arange(E, device=device)
        as_v = as_u + L
        rounds, period = 0, 1
        while True:
            for _ in range(period):
                seen_u, seen_v = visited[u], visited[v]
                iu = torch.where(chosen & seen_v & ~seen_u, u, N + 1)
                iv = torch.where(chosen & seen_u & ~seen_v, v, N + 1)
                choice[iu] = as_u
                choice[iv] = as_v
                visited[iu] = True
                visited[iv] = True
                rounds += 1
            if bool(visited[:N].all()):  # host synchronisation
                return choice[:N]
            if rounds > n_max + 2:
                raise RuntimeError("MAP: the chosen edges do not span every node")
            period = min(2 * period, self.check_every)


class ForestLevel:
    """The forest drawn at one level, with its probabilities.

    Node arrays follow the level's nodes in increasing cell order (node_cell maps them to cells);
    link arrays follow graph.links. The probability fields are None when none were asked for.

    Attributes:
        graph:          the pairing graph Gamma_{k-1}.
        parent:         (n_{node dim},) parent link of each node cell; -1 for roots and non-nodes.
        node_cell:      (N,) the cell of each node.
        root:           (N,) root of each node's tree, as a node index; N for o-trees.
        rounds:         cycle-popping rounds (0 for MAP).
        num_nodes:      (num_graphs,) nodes per graph.
        log_prob:       (num_graphs,) log P(F_k | higher levels).
        score_delta:    per-graph score difference for rb or mc, never a log-probability.
        selected_score: sum of selected conditioned scores when RLOO cancels the shared log Z.
        entropy:        (num_graphs,) H(F_k | higher levels).
        expected_roots: (num_graphs,) expected number of roots, i.e. of critical node cells.
        root_prob:      (N,) P(x is a root).
        link_prob:      (L,) P(sigma in F_k).
        log_q_node:     (N,) log-probability of the event that routes the node: being a root,
                        being in the tree of its root, or being in an o-tree.
        log_q_link:     (L,) the same for each link: unused, used in the tree of its root, or
                        used in an o-tree.
        conditional_scores: detached score replay state when explicitly requested, else None.
    """

    __slots__ = ("graph", "parent", "node_cell", "root", "rounds", "num_nodes", "log_prob", "entropy",
                 "expected_roots", "root_prob", "link_prob", "log_q_node", "log_q_link", "selected_score", "score_delta",
                 "conditional_scores")

    def __init__(self, graph, parent, node_cell, root, rounds, num_nodes, log_prob=None, entropy=None,
                 expected_roots=None, root_prob=None, link_prob=None, log_q_node=None, log_q_link=None) -> None:
        self.graph = graph
        self.parent = parent
        self.node_cell = node_cell
        self.root = root
        self.rounds = int(rounds)
        self.num_nodes = num_nodes
        self.log_prob = log_prob
        self.selected_score = None
        self.score_delta = None
        self.conditional_scores = None
        self.entropy = entropy
        self.expected_roots = expected_roots
        self.root_prob = root_prob
        self.link_prob = link_prob
        self.log_q_node = log_q_node
        self.log_q_link = log_q_link

    @classmethod
    def empty(cls, graph: PairingGraph, parent: Tensor, count: Tensor, dtype: torch.dtype,
              probabilities: ProbabilityRequest = True, shared_copies: int = 1) -> ForestLevel:
        device = parent.device
        none = torch.zeros(0, dtype=torch.long, device=device)
        zeros = torch.zeros(count.shape[0], dtype=dtype, device=device)
        if probabilities in ("rb", "mc"):
            level = cls(graph, parent, none, none, 0, count)
            level.score_delta = zeros
            return level
        if probabilities in ("rloo", "rloo_entropy"):
            level = cls(graph, parent, none, none, 0, count)
            if shared_copies > 1:
                level.selected_score = zeros
            else:
                level.log_prob = zeros
            if probabilities == "rloo_entropy":
                level.entropy = zeros
            return level
        nothing = torch.zeros(0, dtype=dtype, device=device)
        return cls(graph, parent, none, none, 0, count, zeros, zeros, zeros, nothing,
                   torch.zeros(graph.num_links, dtype=dtype, device=device), nothing,
                   torch.zeros(graph.num_links, dtype=dtype, device=device))

    def __repr__(self) -> str:
        return (f"ForestLevel(level={self.graph.level}, nodes={self.node_cell.shape[0]}, "
                f"links={self.graph.num_links}, rounds={self.rounds})")


class MatchingSample:
    """A Morse matching drawn top-down, with what training needs.

    Attributes:
        matching:    the MorseMatching.
        levels:      {k: ForestLevel}.
        log_prob:    (num_graphs,) log-probability of the matching: the sum of the level
                     conditionals. None if a normalizer was omitted.
        score_delta: sum of the level score differences for rb or mc.
        rloo_score:  score-function term on the RLOO-only path. If the common top normalizer
                     was omitted it requires leave-one-out advantages over the original rloo_copies.
        entropy:     (num_graphs,) sum of the level entropies, each conditional on the sampled
                     higher levels. None without probabilities.
        log_routing: {j: (n_j,)} log-probability of each j-cell's routing event, summed over the
                     levels where the cell takes part (0 where its routing is forced). Value
                     gates: exp(log_routing). Straight-through (magic-box) gates:
                     exp(log_routing - log_routing.detach()), equal to 1 in the forward pass.
                     None without probabilities.
        score_replay: optional scorer-only replay, attached by EmpoolLayer on request.
    """

    __slots__ = ("matching", "levels", "log_prob", "entropy", "log_routing", "rloo_score", "rloo_copies",
                 "score_delta", "score_replay")

    def __init__(self, matching, levels, log_prob, entropy, log_routing, *,
                 rloo_score=None, rloo_copies=None, score_delta=None) -> None:
        self.matching = matching
        self.levels = levels
        self.log_prob = log_prob
        self.entropy = entropy
        self.log_routing = log_routing
        self.rloo_score = rloo_score
        self.rloo_copies = rloo_copies
        self.score_delta = score_delta
        self.score_replay = None

    def __repr__(self) -> str:
        rounds = {k: lv.rounds for k, lv in self.levels.items()}
        return (f"MatchingSample(num_graphs={self.matching.complex.num_graphs}, "
                f"critical={self.matching.num_critical()}, rounds={rounds})")


def _size_classes(host: Tensor) -> Tensor:
    return torch.where(host > 0, torch.ceil(torch.log2(host.clamp(min=1).double())).long(), -1)


def _local_ranks(group: Tensor, count: Tensor, *, ordered: bool) -> Tensor:
    """Stable zero-based position within a group, in the input ordering."""
    pos = torch.arange(group.numel(), device=group.device)
    if not ordered:
        order = torch.argsort(group, stable=True)
        pos = torch.empty_like(pos).scatter_(0, order, pos)
    return pos - (count.cumsum(0) - count)[group]


def _chain_uniforms(nodes: Tensor, links: Tensor, count: Tensor, host: Tensor, weight: Tensor, generator) -> Tensor:
    """Assign each edge the draw it would receive in the per-graph padded noise tables."""
    link_count = torch.bincount(links, minlength=count.numel())
    edge_count = (count + link_count).cpu()
    group = torch.cat([nodes, links])
    rank = torch.cat([_local_ranks(nodes, count, ordered=True),
                      count[links] + _local_ranks(links, link_count, ordered=True)])
    keys = torch.empty_like(weight)
    classes = _size_classes(host)
    for c in torch.unique(classes).tolist():
        members = (classes == c).nonzero().flatten()
        slot = torch.full_like(count, -1)
        slot[members.to(count.device)] = torch.arange(members.numel(), device=count.device)
        col = slot[group]
        mine = col >= 0
        noise = torch.rand(int(edge_count[members].max()), members.numel(), dtype=weight.dtype,
                           device=weight.device, generator=generator)
        keys[mine] = noise[rank[mine], col[mine]]
    return keys


def _component_labels(n: int, x: Tensor, y: Tensor, n_max: int) -> Tensor:
    """Hook larger roots to smaller adjacent roots and compress the resulting forest.

    Ground options have y == x here. They cannot join two components.
    """
    roots = torch.arange(n, device=x.device)
    while x.numel():
        u, v = roots[x], roots[y]
        hooked = roots.scatter_reduce(0, torch.maximum(u, v), torch.minimum(u, v), "amin")
        if torch.equal(hooked, roots):
            break
        for _ in range(n_max.bit_length()):
            hooked = hooked[hooked]
        roots = hooked
    return roots


class _Blocks:
    """Dense graph or component blocks of one level, grouped by size class and stored flat.

    A block with n nodes has class ceil(log2 n). Blocks in the same class are padded
    to its largest count s. Each owns an s x s row-major
    block at its matrix offset and s slots at its vector offset. Rows past n are identity.
    """

    __slots__ = ("buckets", "graph_buckets", "numel", "vec_numel", "local", "row", "diag", "vpos",
                 "group", "count", "split")

    @classmethod
    def for_links(cls, count: Tensor, host: Tensor, node_graph: Tensor, x: Tensor, y: Tensor, split: bool):
        """Keep original node IDs for all gathers. Only storage and local ranks are permuted."""
        if split and (n_max := int(host.max())) > 1:
            labels = _component_labels(node_graph.numel(), x, y, n_max)
            reps, group, sizes = torch.unique(labels, sorted=True, return_inverse=True, return_counts=True)
            if reps.numel() > int((host > 0).sum()):
                return cls(sizes, sizes.cpu(), group, owners=node_graph[reps])
        return cls(count, host, node_graph)

    def __init__(self, count: Tensor, host: Tensor, node_graph: Tensor, owners: Tensor | None = None) -> None:
        device = count.device
        self.group, self.count = node_graph, count
        self.split = owners is not None
        B = count.numel()
        size = torch.zeros(B, dtype=torch.long)
        mat = torch.zeros(B, dtype=torch.long)
        vec = torch.zeros(B, dtype=torch.long)
        cls = _size_classes(host)
        self.buckets = []
        m0 = v0 = 0
        for c in torch.unique(cls).tolist():
            if c < 0:
                continue
            members = (cls == c).nonzero().squeeze(1)
            s, n = int(host[members].max()), int(members.numel())
            pos = torch.arange(n)
            size[members], mat[members], vec[members] = s, m0 + pos * s * s, v0 + pos * s
            on_device = members.to(device)
            self.buckets.append((s, n, m0, v0, on_device, count[on_device]))
            m0, v0 = m0 + n * s * s, v0 + n * s
        self.numel, self.vec_numel = m0, v0
        size, mat, vec = size.to(device), mat.to(device), vec.to(device)
        self.graph_buckets = self.buckets if owners is None else [
            (s, n, m0, v0, owners[members], counts) for s, n, m0, v0, members, counts in self.buckets
        ]
        self.local = _local_ranks(node_graph, count, ordered=not self.split)
        self.row = mat[node_graph] + self.local * size[node_graph]
        self.diag = self.row + self.local
        self.vpos = vec[node_graph] + self.local

    def matrix(self, wa: Tensor, wb: Tensor, e0: Tensor, e1s: Tensor, inter: Tensor) -> Tensor:
        """M, flat, with one trailing dump slot: diag(e^a) plus the links' Laplacian; ground links touch the
        diagonal only."""
        dump = self.numel
        pos = torch.cat([
            self.diag, self.diag[e0], torch.where(inter, self.diag[e1s], dump),
            torch.where(inter, self.row[e0] + self.local[e1s], dump),
            torch.where(inter, self.row[e1s] + self.local[e0], dump),
        ])
        base = torch.zeros(self.numel + 1, dtype=wa.dtype, device=wa.device)
        for s, n, m0, _, _, counts in self.buckets:
            pad = torch.arange(s, device=wa.device)[None, :] >= counts[:, None]
            base[m0:m0 + n * s * s].view(n, s, s).diagonal(dim1=1, dim2=2).copy_(pad)
        return base.index_add(0, pos, torch.cat([wa, wb, wb, -wb, -wb]))

    def absorption(self, K: Tensor, wb: Tensor, e0: Tensor, ground: Tensor) -> Tensor:
        """A = K g with g[z] = sum of e^b over ground links at z: the probability that the walk from each node is
        absorbed by the ground. Flat vector layout, with a trailing dump slot."""
        dump = self.vec_numel
        g = torch.zeros(self.vec_numel + 1, dtype=wb.dtype, device=wb.device)
        g = g.index_add(0, torch.where(ground, self.vpos[e0], dump), wb)
        parts = [torch.bmm(K[m0:m0 + n * s * s].view(n, s, s), g[v0:v0 + n * s].view(n, s, 1)).view(-1)
                 for s, n, m0, v0, _, _ in self.buckets]
        return torch.cat(parts + [g.new_zeros(1)])


def _cholesky_logdet(matrix: Tensor) -> tuple[Tensor, Tensor]:
    chol, _ = torch.linalg.cholesky_ex(matrix)
    return chol, 2 * chol.diagonal(dim1=1, dim2=2).log().sum(1)


class _LogDet(torch.autograd.Function):
    """Only log det M. Save Cholesky factors; form dlogdet * M^-T directly in backward."""

    @staticmethod
    def forward(ctx, M: Tensor, buckets: list, num_graphs: int):
        logdet = M.new_zeros(num_graphs)
        factors = []
        for s, n, m0, _, members, _ in buckets:
            matrix = M[m0:m0 + n * s * s].view(n, s, s)
            if s == 1:
                factor, values = matrix.reciprocal(), matrix.flatten().log()
            else:
                factor, values = _cholesky_logdet(matrix)
            logdet.index_add_(0, members, values)
            factors.append(factor)
        ctx.buckets, ctx.numel = buckets, M.numel()
        ctx.save_for_backward(*factors)
        return logdet

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dlogdet: Tensor):
        dM = dlogdet.new_zeros(ctx.numel)
        for factor, (s, n, m0, _, members, _) in zip(ctx.saved_tensors, ctx.buckets):
            grad = dM[m0:m0 + n * s * s].view(n, s, s)
            if s == 1:
                grad.copy_(factor)
            else:
                torch.cholesky_inverse(factor, out=grad)
            grad.mul_(dlogdet[members, None, None])
        return dM, None, None


class _Kernel(torch.autograd.Function):
    """K = M^-1 and log det M for every block of the flat M. Backward: dM = -K dK K + dlogdet K
    (K is symmetric)."""

    @staticmethod
    def forward(ctx, M: Tensor, buckets: list, num_graphs: int):
        K = torch.zeros_like(M)
        logdet = M.new_zeros(num_graphs)
        for s, n, m0, _, members, _ in buckets:
            matrix = M[m0:m0 + n * s * s].view(n, s, s)
            inverse = K[m0:m0 + n * s * s].view_as(matrix)
            if s == 1:
                torch.reciprocal(matrix, out=inverse)
                values = matrix.flatten().log()
            else:
                chol, values = _cholesky_logdet(matrix)
                torch.cholesky_inverse(chol, out=inverse)
            logdet.index_add_(0, members, values)
        ctx.buckets = buckets
        ctx.save_for_backward(K)
        ctx.set_materialize_grads(False)
        return K, logdet

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dK: Tensor | None, dlogdet: Tensor | None):
        (K,) = ctx.saved_tensors
        dM = torch.zeros_like(K)
        for s, n, m0, _, members, _ in ctx.buckets:
            k = K[m0:m0 + n * s * s].view(n, s, s)
            g = dM[m0:m0 + n * s * s].view(n, s, s)
            if dK is not None:
                upstream = dK[m0:m0 + n * s * s].reshape(n, s, s)
                if s == 1:
                    g.sub_(k.square() * upstream)
                else:
                    g.sub_(torch.bmm(torch.bmm(k, upstream), k))
            if dlogdet is not None:
                g.add_(k * dlogdet[members].view(n, 1, 1))
        return dM, None, None


def _compact_options(keep, remaining, node, target, choice):
    """Reindex whole busy graphs, preserving ground targets and dropping dump options.

    The host already knows the retained node count. Concatenating the masks
    needs only one variable-length selection for both sets of indices.
    """
    n = keep.numel()
    keep_opt = torch.cat([keep, keep.new_zeros(1)])[node]
    indices = torch.cat([keep, keep_opt]).nonzero().flatten()
    rows, opts = indices[:remaining], indices[remaining:] - n
    # Only retained entries are read. Endpoints belong to the same graph,
    # except for the ground sentinel, which moves from n to remaining.
    remap = node.new_empty(n + 1)
    remap[rows] = torch.arange(remaining, device=node.device)
    remap[n].fill_(remaining)
    opt_remap = node.new_empty(node.numel())
    opt_remap[opts] = torch.arange(opts.numel(), device=node.device)
    return rows, opts, remap[node[opts]], remap[target[opts]], opt_remap[choice[rows]]


class _ArrowDraw:
    """Gumbel-max over outgoing options. The returned scratch view is valid until the next draw."""

    def __init__(self, node, logw, n, generator):
        self.node, self.logw, self.generator = node, logw, generator
        self.ids = torch.arange(node.numel(), device=node.device)
        self.key = torch.empty_like(logw)
        self.best = logw.new_empty(n + 1)
        self.choice = node.new_empty(n + 1)

    def __call__(self):
        key = self.key.uniform_(generator=self.generator)
        key.log_().neg_().log_()
        torch.sub(self.logw, key, out=key)
        self.best.fill_(-torch.inf).scatter_reduce_(0, self.node, key, "amax")
        size = self.node.numel()
        win = torch.where(key == self.best.index_select(0, self.node), self.ids, size)
        self.choice.fill_(size).scatter_reduce_(0, self.node, win, "amin")
        return self.choice[:-1]


def _follow(step: Tensor, n_max: int, flip: Tensor | None = None, auxiliary: Tensor | None = None):
    """Trace both forests in one pass, accumulating signs on the main forest only.

    Each forest has its own fixed ground. The longest path, including a last
    step to ground, has at most n_max arrows even in a disjoint batch.
    """
    n = step.numel()
    parts = [step, step.new_full((1,), n)]
    if auxiliary is not None:
        parts.extend((auxiliary + (n + 1), step.new_full((1,), 2 * n + 1)))
    jump = torch.cat(parts)
    if flip is not None:
        flip = torch.cat([flip, flip.new_zeros(1)])
    for _ in range((n_max - 1).bit_length()):
        if flip is not None:
            flip = flip ^ flip.index_select(0, jump[:n + 1])
        jump = jump.index_select(0, jump)
    aux_root = jump[n + 1:-1] - (n + 1) if auxiliary is not None else None
    # ForestLevel keeps the main roots for the whole batch. Avoid retaining
    # the auxiliary half of the joint pointer buffer along with them.
    root = jump[:n] if auxiliary is None else jump[:n].clone()
    return root, flip[:n] if flip is not None else None, aux_root


def _cell_trees(graph: PairingGraph, cells: Tensor, root: Tensor, flip: Tensor):
    """Translate compact roots back to full cell IDs. Outside and unavailable cells use -1."""
    n = cells.numel()
    if n == graph.num_nodes:
        return (root if graph.primal else torch.where(root == n, -1, root)), flip
    labels = torch.cat([cells, cells.new_full((1,), -1)])
    roots = cells.new_full((graph.num_nodes,), -1)
    signs = flip.new_zeros(graph.num_nodes)
    roots[cells] = labels[root]
    signs[cells] = flip
    return roots, signs


def _boruvka(u: Tensor, v: Tensor, w: Tensor, N: int, n_max: int) -> Tensor:
    """Maximum spanning tree of the graph on 0..N (N the super-root), as a mask over the edges.

    Each component takes its heaviest outgoing edge; ties go to the smaller edge id, so the
    only cycles among the choices are two components choosing the same edge. Every component
    without the super-root merges each round, so a graph with n nodes needs at most
    bit_length(n) + 1 rounds; the merge pointers form chains of length at most 2 n_max + 2.
    """
    device = u.device
    E = u.shape[0]
    labels = torch.arange(N + 1, device=device)
    comp = labels.clone()
    chosen = torch.zeros(E + 1, dtype=torch.bool, device=device)
    ids = torch.arange(E, device=device)
    jumps = max(1, (2 * n_max + 2).bit_length())
    for _ in range((n_max + 1).bit_length() + 1):
        cu, cv = comp[u], comp[v]
        out = cu != cv
        ku, kv = torch.where(out, cu, N + 1), torch.where(out, cv, N + 1)
        best = torch.full((N + 2,), float("-inf"), dtype=w.dtype, device=device)
        best = best.scatter_reduce_(0, ku, w, "amax").scatter_reduce_(0, kv, w, "amax")
        pick = torch.full((N + 2,), E, dtype=torch.long, device=device)
        pick = pick.scatter_reduce_(0, ku, torch.where(w == best[ku], ids, E), "amin")
        pick = pick.scatter_reduce_(0, kv, torch.where(w == best[kv], ids, E), "amin")[:N + 1]
        has = pick < E
        e = pick.clamp(max=E - 1)
        eu, ev = comp[u[e]], comp[v[e]]
        parent = torch.where(has, torch.where(eu == labels, ev, eu), labels)
        parent = torch.where((parent[parent] == labels) & (labels < parent), labels, parent)
        for _ in range(jumps):
            parent = parent[parent]
        comp = parent[comp]
        chosen[torch.where(has, pick, E)] = True
    return chosen[:E]


def _repeat(values: Tensor, copies: int) -> Tensor:
    return values.repeat(copies) if copies > 1 else values


def _per_graph(values: Tensor, graph: Tensor, num_graphs: int) -> Tensor:
    return values.new_zeros(num_graphs).index_add(0, graph, values)
