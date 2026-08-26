package connectfour

import kotlin.math.sqrt
import kotlin.random.Random

/**
 * One position in the search tree.
 *
 * Deliberately mutable, unlike Board/Value/Tensor: the entire point of
 * this data structure is to accumulate visitCount/totalValue in place
 * as simulations repeatedly pass through it, so there's no benefit to
 * immutability here the way there is for a computation graph node.
 *
 * IMPORTANT convention: value (totalValue, meanValue) is always from
 * the perspective of playerToMove - the player about to act AT THIS
 * NODE - not X's perspective the way tictactoe.Minimax's scores are.
 * +1 means great for playerToMove, -1 means bad for them. Since the
 * player to move alternates every ply, a value has to be negated every
 * time it crosses from a node to its parent - see Mcts.backup().
 */
class MctsNode(val board: Board, val playerToMove: Int, val prior: Double) {
    val children: MutableMap<Int, MctsNode> = mutableMapOf()
    var visitCount: Int = 0
    var totalValue: Double = 0.0

    val meanValue: Double get() = if (visitCount == 0) 0.0 else totalValue / visitCount
    val isExpanded: Boolean get() = children.isNotEmpty()
}

/**
 * Monte Carlo Tree Search, PUCT-guided, with a placeholder policy and
 * value: a uniform prior over legal moves (instead of a trained
 * policy head) and a random-playout rollout (instead of a trained
 * value head). Once a policy/value network exists, both placeholders
 * swap out for a single forward pass at expand() - the tree mechanics
 * (select/expand/backup) don't change.
 *
 * random is injected (rather than using the global RNG) so tests can
 * pass a fixed seed and get a fully reproducible search tree.
 */
class Mcts(
    private val explorationConstant: Double = 1.4,
    private val random: Random = Random.Default
) {

    fun search(board: Board, playerToMove: Int, simulations: Int): MctsNode {
        val root = MctsNode(board, playerToMove, prior = 1.0)
        repeat(simulations) { runSimulation(root) }
        return root
    }

    fun bestMove(board: Board, playerToMove: Int, simulations: Int): Int {
        require(!board.isTerminal()) { "Game is already over, no move to make" }
        val root = search(board, playerToMove, simulations)
        return root.children.maxBy { (_, child) -> child.visitCount }.key
    }

    private fun runSimulation(root: MctsNode) {
        val path = mutableListOf(root)
        var node = root

        while (node.isExpanded && node.board.outcome() == null) {
            node = selectChild(node)
            path += node
        }

        val value = if (node.board.outcome() != null) {
            terminalValue(node)
        } else {
            expand(node)
            rollout(node.board, node.playerToMove)
        }

        backup(path, value)
    }

    /** PUCT: argmax over children of Q(child) + exploration bonus. */
    private fun selectChild(node: MctsNode): MctsNode {
        return node.children.values.maxBy { child ->
            // child.meanValue is from the CHILD's to-move player's perspective,
            // i.e. the opponent of node's mover - negate to score it from node's.
            val q = -child.meanValue
            val u = explorationConstant * child.prior * sqrt(node.visitCount.toDouble()) / (1 + child.visitCount)
            q + u
        }
    }

    /** Creates one child per legal move, each with a uniform prior - the "placeholder policy". */
    private fun expand(node: MctsNode) {
        val moves = node.board.availableMoves()
        val prior = 1.0 / moves.size
        for (move in moves) {
            val childBoard = node.board.makeMove(move, node.playerToMove)
            node.children[move] = MctsNode(childBoard, -node.playerToMove, prior)
        }
    }

    /**
     * A terminal node's value, from its own playerToMove's perspective, is
     * always a loss or a draw - never a win. That's not a bug: nobody can be
     * "to move" in a position where they just won, since the game already
     * ended on the PREVIOUS ply, made by the other player.
     */
    private fun terminalValue(node: MctsNode): Double = when (node.board.outcome()) {
        is GameOutcome.Win -> -1.0
        GameOutcome.Draw -> 0.0
        null -> throw IllegalStateException("terminalValue() called on a non-terminal node")
    }

    /** Plays uniformly random legal moves to a terminal state - the "placeholder value". */
    private fun rollout(startBoard: Board, startPlayer: Int): Double {
        var board = startBoard
        var player = startPlayer
        while (true) {
            val outcome = board.outcome()
            if (outcome != null) {
                return when (outcome) {
                    GameOutcome.Draw -> 0.0
                    is GameOutcome.Win -> if (outcome.player == startPlayer) 1.0 else -1.0
                }
            }
            val move = board.availableMoves().random(random)
            board = board.makeMove(move, player)
            player = -player
        }
    }

    /** Walks the visited path root -> leaf in reverse, negating value at every ply crossed. */
    private fun backup(path: List<MctsNode>, leafValue: Double) {
        var value = leafValue
        for (node in path.asReversed()) {
            node.visitCount++
            node.totalValue += value
            value = -value
        }
    }
}
