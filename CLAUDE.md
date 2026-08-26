# Kotlin Deep Learning Engine

## Purpose (read before helping)

I'm a software consultant with strong Python skills and zero prior Kotlin experience when this project started. Goals, in order:

1. **Learn Kotlin properly** - not translated Python. Point out idiomatic Kotlin (sealed classes, null safety, scope functions, extension functions, enums-with-behavior, higher-order functions, coroutines, data classes) where they genuinely fit, even where a simpler approach would technically work. Don't force one where it doesn't fit.
2. **Build a portfolio piece for a software-consultant audience** - "developer/tech" flavored (algorithms, systems engineering, shipping something usable). Deliberately NOT cybernetics/robotics-themed - that ground is already covered elsewhere in my portfolio.
3. **Actually understand the math and the code**, not just have it work.

**Act as a teacher, not just an implementer.** Explain reasoning and concepts as you go - don't hand over working code silently. When something breaks, diagnose the real cause before fixing it, and say what the cause was, not just that it's fixed now.

## What the project is

A deep learning framework built from scratch in Kotlin (inspired by Karpathy's micrograd - no PyTorch/TensorFlow), evolving in phases:

- **Phase 0 (done)**: a scalar autograd engine + MLP, trained to imitate a minimax tic-tac-toe solver, playable via a CLI.
- **Phase 1 (in progress)**: a batched tensor autograd engine - the "how deep learning frameworks work under the hood" systems story, built alongside Phase 0 without touching it.
- **Phase 2 (planned)**: a self-play Connect Four agent (MCTS + policy/value network, AlphaZero-style, no oracle) built on the Phase 1 engine - needs batching because self-play generates far more data than Phase 0's oracle-imitation ever did.
- **Phase 3 (planned)**: a Ktor web service + browser UI to play the trained agent - the "ships something a person can actually use" story.

## Current architecture

- `autograd/Value.kt` - scalar reverse-mode autograd (computation graph + topological-sort backprop). Deliberately NOT a data class - `backward()`'s topo sort needs reference identity to detect visited nodes, not value equality.
- `nn/{Neuron,Layer,Mlp,Activation}.kt` - scalar MLP built on `Value`. Output layer is LINEAR, hidden layers TANH (`Activation` enum with an `apply` method) - a tanh output saturates right at the extremes of the training targets (win/loss scores near ±1) and kills the gradient needed to reach them.
- `tictactoe/{Board,Minimax,DataGenerator,GameOutcome}.kt` - game logic, minimax solver, training-data generation, a sealed-class game outcome (`Win(player)` / `Draw`).
- `Trainer.kt` - `trainModel`/`trainWithEarlyStopping`, shared by `Trainmlp.kt` (diagnostics) and `PlayGame.kt` (interactive CLI game). Loss is weighted by each position's "stakes" (best-move-score minus worst-move-score) - a plain average loss let the network reliably miss rare-but-decisive "block or lose" positions, since they're vastly outnumbered by positions where several moves tie.
- `evaluateAccuracy` (in `Trainmlp.kt`) is player-aware: `moveScores` are absolute, X-favoring minimax values, so "best move" means the highest score when X is to move but the LOWEST score when O is to move. Any move-selection logic (training, evaluation, or `PlayGame.kt`'s AI) must branch on whose turn it is - getting this backwards makes O play to help X win.
- `tensor/`, `tensornn/` (Phase 1) - batched 2D tensor autograd (`Tensor`: flat row-major `DoubleArray`, NOT a data class, same reference-identity reason as `Value`) and a batched `TensorMLP`, proven correct against the scalar engine via `kotlin.test` (finally using the `testImplementation(kotlin("test"))` dependency that sat unused through Phase 0).

## Known, accepted limitation

The tic-tac-toe network still occasionally misplays very early-game "opening theory" positions (e.g. the single distinct board reachable after X opens center) where every immediate move looks equally fine but one choice sets up an unavoidable loss several moves later. That requires deep lookahead learned from a single training example and isn't worth chasing further here - minimax already solves tic-tac-toe perfectly and instantly; the point of this project is the ML fundamentals, not out-competing a solved game.

## Working preferences

- Verify before claiming success: compile after every change, run the actual training/game/tests, read the real output rather than assuming.
- One diagnosed cause -> one targeted fix at a time, not several changes bundled together - makes it possible to tell what actually helped.
- Flag genuine Kotlin idiom opportunities as they come up (recent examples: `enum class Activation` with behavior, a `sealed class GameOutcome`, a `Board.outcome()` extension function, higher-order `onEpoch`/`onCheckpoint` callbacks with default no-op lambdas, null-safe `readlnOrNull()?.trim()?.toIntOrNull()` for CLI input) - but don't force one where it doesn't fit (e.g. coroutines have no genuine use yet at this project's scale; flagged for Phase 2's self-play games instead).
