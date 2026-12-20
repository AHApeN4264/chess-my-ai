import os
import sys
import chess
from config import BEST_MODEL_PATH, resolve_device
from engine.uci import UCIEngine
from engine.search import SearchLimits

CATEGORY_BRILLIANT = "brilliant"
CATEGORY_BEST = "best"
CATEGORY_GOOD = "good"
CATEGORY_INACCURACY = "inaccuracy"
CATEGORY_MISTAKE = "mistake"
CATEGORY_BLUNDER = "blunder"


def classify_loss(loss_cp, is_best=False, is_sacrifice=False):
    if is_best:
        if is_sacrifice:
            return CATEGORY_BRILLIANT
        return CATEGORY_BEST
    if loss_cp < 25:
        return CATEGORY_GOOD
    if loss_cp < 75:
        return CATEGORY_INACCURACY
    if loss_cp < 180:
        return CATEGORY_MISTAKE
    return CATEGORY_BLUNDER


def get_category_ru(category):
    names = {
        CATEGORY_BRILLIANT: "Блестящий ход!!",
        CATEGORY_BEST: "Лучший ход!",
        CATEGORY_GOOD: "Хороший ход",
        CATEGORY_INACCURACY: "Неточность?!",
        CATEGORY_MISTAKE: "Ошибка?",
        CATEGORY_BLUNDER: "Грубый зевок??",
    }
    return names.get(category, category)


class AICritic:
    """AI Critic analyzing model moves, identifying tactical mistakes,

    and generating actionable training recommendations to improve models.
    """

    def __init__(self, model_path=BEST_MODEL_PATH):
        self.engine = UCIEngine(model_path=model_path)

    def analyze_move(self, board, played_move, depth=4, movetime=350):
        """Analyzes a played move on a given board position."""
        if played_move not in board.legal_moves:
            return None

        limits = SearchLimits(depth=depth, movetime=movetime)

                                  
        board_copy = board.copy()
        best_move, best_score, pv = self.engine.searcher.iterative_deepening(
            board_copy, limits
        )
        if best_move is None:
            best_move = list(board.legal_moves)[0]

        eval_before = best_score
        is_same_move = played_move == best_move

                                                                                 
        board.push(played_move)
        limits_opp = SearchLimits(depth=depth, movetime=movetime)
        _, opp_score, _ = self.engine.searcher.iterative_deepening(
            board.copy(), limits_opp
        )
        eval_after = -opp_score
        board.pop()

        loss = max(0, eval_before - eval_after)

                                               
        is_sacrifice = False
        if is_same_move:
            is_sac = (
                board.is_capture(played_move)
                and board.piece_at(played_move.from_square)
                and board.piece_at(played_move.to_square)
                and board.piece_at(played_move.from_square).piece_type
                > board.piece_at(played_move.to_square).piece_type
            )
            if is_sac and eval_after >= eval_before - 10:
                is_sacrifice = True

        category = classify_loss(
            loss, is_best=is_same_move, is_sacrifice=is_sacrifice
        )

                            
        diagnosis = self._diagnose_move(
            board, played_move, best_move, eval_before, eval_after, category
        )

        best_san = board.san(best_move)
        played_san = board.san(played_move)

        return {
            "played_move": played_move.uci(),
            "played_san": played_san,
            "best_move": best_move.uci(),
            "best_san": best_san,
            "eval_before": eval_before,
            "eval_after": eval_after,
            "eval_loss": loss,
            "category": category,
            "category_ru": get_category_ru(category),
            "diagnosis": diagnosis["text"],
            "suggestion": diagnosis["suggestion"],
            "training_tip": diagnosis["training_tip"],
        }

    def _diagnose_move(
        self, board, played_move, best_move, eval_before, eval_after, category
    ):
        from_sq = played_move.from_square
        to_sq = played_move.to_square
        moving_piece = board.piece_at(from_sq)
        piece_name = (
            chess.piece_name(moving_piece.piece_type).capitalize()
            if moving_piece
            else "Фигура"
        )
        piece_ru = {
            chess.PAWN: "Пешка",
            chess.KNIGHT: "Конь",
            chess.BISHOP: "Слон",
            chess.ROOK: "Ладья",
            chess.QUEEN: "Ферзь",
            chess.KING: "Король",
        }.get(moving_piece.piece_type if moving_piece else 0, "Фигура")

                                        
        board.push(played_move)
        attackers = board.attackers(board.turn, to_sq)
        defenders = board.attackers(not board.turn, to_sq)
        hung_piece = len(attackers) > len(defenders) and (
            moving_piece and moving_piece.piece_type != chess.PAWN
        )
        allows_mate = eval_after <= -900000
        board.pop()

        if category == CATEGORY_BRILLIANT:
            return {
                "text": f"Блестящее позиционное решение! Жертва материала оправдана сокрушительной атакой.",
                "suggestion": "Идеальный выбор, развивающий решающую инициативу.",
                "training_tip": "Модель успешно находит комбинационные решения с глубоким расчетом.",
            }

        if category == CATEGORY_BEST:
            return {
                "text": f"Сильнейший ход в позиции. {piece_ru} находит оптимальное поле.",
                "suggestion": f"Ход {board.san(played_move)} сохраняет максимальное преимущество.",
                "training_tip": "Оценка совпадает с первой линией поиска.",
            }

        if category == CATEGORY_GOOD:
            return {
                "text": f"Надёжный ход, хотя движок чуть больше предпочитал {board.san(best_move)}.",
                "suggestion": f"Вместо этого можно было рассмотреть {board.san(best_move)}.",
                "training_tip": "Разница минимальна, ход входит в диапазон допустимых.",
            }

        if category == CATEGORY_INACCURACY:
            return {
                "text": f"Небольшая неточность (-{eval_before - eval_after} cp). Ход упускает часть давления.",
                "suggestion": f"Лучше было сыграть {board.san(best_move)}, поддерживая инициативу.",
                "training_tip": "Рекомендуется обучать модель на позициях миттельшпиля с выбором между активным и пассивным планом.",
            }

        if category == CATEGORY_MISTAKE:
            if hung_piece:
                return {
                    "text": f"Ошибка: {piece_ru} встаёт под бой без должной защиты на {chess.square_name(to_sq)}.",
                    "suggestion": f"Следовало сыграть {board.san(best_move)}.",
                    "training_tip": "Модель слаба в расчете взятий защищенных и незащищенных фигур. Обучить сеть на тактических задачах.",
                }
            return {
                "text": f"Ощутимая ошибка (-{eval_before - eval_after} cp). Позиция резко ухудшается.",
                "suggestion": f"Следовало предпочесть {board.san(best_move)}.",
                "training_tip": "Необходимо добавить веса за контроль ключевых полей и связок.",
            }

                 
        if allows_mate:
            return {
                "text": f"Катастрофический зевок: ход допускает форсированный мат соперника!",
                "suggestion": f"Единственной защитой было {board.san(best_move)}.",
                "training_tip": "Критическая проблема: отсутствие поиска матовых сеток в форсированных вариантах.",
            }
        if hung_piece:
            return {
                "text": f"Грубый зевок: {piece_ru} бесплатно отдаётся сопернику на {chess.square_name(to_sq)}!",
                "suggestion": f"Необходимо было играть {board.san(best_move)}.",
                "training_tip": "Слабость модели: тактическая слепота к незащищенным фигурам (Hanging pieces). Сгенерировать датасет с разменами.",
            }
        return {
            "text": f"Грубый зевок (-{eval_before - eval_after} cp), отдающий решающее преимущество сопернику.",
            "suggestion": f"Обязательно нужно было играть {board.san(best_move)}.",
            "training_tip": "Сеть не видит контрудар соперника. Требуется обучение на форсированных тактических ударах.",
        }

    def critique_game(self, move_history_san_or_uci, depth=4, movetime=250):
        """Analyzes all moves of a game, evaluates accuracy, and builds an executive report."""
        board = chess.Board()
        analyzed_moves = []

        white_stats = {
            "moves": 0,
            "loss": 0,
            "blunders": 0,
            "mistakes": 0,
            "inaccuracies": 0,
            "best": 0,
        }
        black_stats = {
            "moves": 0,
            "loss": 0,
            "blunders": 0,
            "mistakes": 0,
            "inaccuracies": 0,
            "best": 0,
        }

        ply = 0
        for move_item in move_history_san_or_uci:
                        
            move = None
            try:
                move = board.parse_san(move_item)
            except Exception:
                try:
                    move = chess.Move.from_uci(move_item)
                    if move not in board.legal_moves:
                        move = None
                except Exception:
                    move = None

            if move is None:
                break

            ply += 1
            turn = board.turn
            report = self.analyze_move(
                board, move, depth=depth, movetime=movetime
            )
            if report:
                report["ply"] = ply
                report["move_num"] = (ply + 1) // 2
                report["turn"] = "white" if turn == chess.WHITE else "black"
                analyzed_moves.append(report)

                stats = white_stats if turn == chess.WHITE else black_stats
                stats["moves"] += 1
                stats["loss"] += report["eval_loss"]
                cat = report["category"]
                if cat in (CATEGORY_BEST, CATEGORY_BRILLIANT):
                    stats["best"] += 1
                elif cat == CATEGORY_INACCURACY:
                    stats["inaccuracies"] += 1
                elif cat == CATEGORY_MISTAKE:
                    stats["mistakes"] += 1
                elif cat == CATEGORY_BLUNDER:
                    stats["blunders"] += 1

            board.push(move)

        def calc_accuracy(stats):
            if stats["moves"] == 0:
                return 100.0
            avg_loss = stats["loss"] / stats["moves"]
                                                                           
            import math

            acc = 100.0 * math.exp(-0.012 * avg_loss)
            return round(max(0.0, min(100.0, acc)), 1)

        white_acc = calc_accuracy(white_stats)
        black_acc = calc_accuracy(black_stats)

                                                                        
        key_blunders = [
            m
            for m in analyzed_moves
            if m["category"] in (CATEGORY_BLUNDER, CATEGORY_MISTAKE)
        ]

        recommendations = []
        if any(m["category"] == CATEGORY_BLUNDER for m in analyzed_moves):
            recommendations.append(
                "🔥 **Устранить зевки фигур**: обнаружены грубые тактические ошибки с потерей материала. "
                "Рекомендуется включить в обучение датасет с форсированными разменами и связками."
            )
        if any(m["category"] == CATEGORY_MISTAKE for m in analyzed_moves):
            recommendations.append(
                "🎯 **Улучшить позиционную оценку**: модель допускает ошибки в оценке активности фигур. "
                "Рекомендуется добавить веса Piece-Square Tables (PST) за владение центром и открытыми линиями."
            )
        if white_acc >= 85 and black_acc >= 85:
            recommendations.append(
                "⭐ **Высокая точность**: обе стороны играли солидно. Для дальнейшего прогресса увеличьте "
                "глубину поиска до 6-8 полуходов или обучите модель с большим числом эпох."
            )
        else:
            recommendations.append(
                "📈 **Обучение через Self-Play**: запустите `python main.py selfplay` для генерации 500+ партий "
                "и дообучения весов на собственных ошибках."
            )

        return {
            "total_plies": ply,
            "white_accuracy": white_acc,
            "black_accuracy": black_acc,
            "white_stats": white_stats,
            "black_stats": black_stats,
            "moves_critique": analyzed_moves,
            "recommendations": recommendations,
        }
