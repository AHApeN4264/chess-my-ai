"""
Grandmaster Opening Book for Chess AI.
Provides instant, high-quality opening moves for the first 4-12 plies.
Reduces search overhead in the opening and guarantees sound development.
"""

import random
import chess


def _fen_key(board):
    parts = board.fen().split()
                                                                              
    return f"{parts[0]} {parts[1]} {parts[2]}"


OPENING_BOOK = {
                             
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq": [
        ("e2e4", 45, "Королевская пешка (1. e4)"),
        ("d2d4", 40, "Ферзевая пешка (1. d4)"),
        ("c2c4", 10, "Английское начало (1. c4)"),
        ("g1f3", 5, "Дебют Рети (1. Nf3)"),
    ],

                              
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq": [
        ("c7c5", 45, "Сицилианская защита (1... c5)"),
        ("e7e5", 35, "Открытый дебют (1... e5)"),
        ("e7e6", 10, "Французская защита (1... e6)"),
        ("c7c6", 10, "Защита Каро-Канн (1... c6)"),
    ],

                               
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": [
        ("g1f3", 85, "Сицилианская: 2. Nf3"),
        ("b1c3", 15, "Закрытая сицилианская (2. Nc3)"),
    ],
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq": [
        ("d7d6", 50, "Сицилианская: 2... d6 (Найдорф/Дракон)"),
        ("b8c6", 35, "Сицилианская: 2... Nc6"),
        ("e7e6", 15, "Сицилианская: 2... e6 (Паульсен)"),
    ],
    "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": [
        ("d2d4", 90, "Открытая сицилианская: 3. d4"),
    ],
    "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq": [
        ("f3d4", 95, "Сицилианская: 4. Nxd4"),
    ],
    "rnbqkbnr/pp2pppp/3p4/8/3NP3/8/PPP2PPP/RNBQKB1R b KQkq": [
        ("g8f6", 95, "Сицилианская: 4... Nf6"),
    ],
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq": [
        ("b1c3", 95, "Сицилианская: 5. Nc3"),
    ],
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq": [
        ("a7a6", 55, "Вариант Найдорфа (5... a6)"),
        ("g7g6", 30, "Вариант Дракона (5... g6)"),
        ("e7e6", 15, "Схевенинген (5... e6)"),
    ],

                                
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": [
        ("g1f3", 90, "Открытые дебюты: 2. Nf3"),
        ("b1c3", 10, "Венская партия (2. Nc3)"),
    ],
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq": [
        ("b8c6", 80, "Ход 2... Nc6"),
        ("g8f6", 20, "Русская партия (2... Nf6)"),
    ],
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": [
        ("f1b5", 55, "Испанская партия (3. Bb5)"),
        ("f1c4", 35, "Итальянская партия (3. Bc4)"),
        ("d2d4", 10, "Шотландская партия (3. d4)"),
    ],
                         
    "r1bqkbnr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq": [
        ("c2c3", 60, "Итальянская: 4. c3 (Джуоко Пиано)"),
        ("d2d3", 40, "Итальянская: 4. d3 (Тишайшая игра)"),
    ],
                          
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq": [
        ("b5a4", 85, "Испанская: 4. Ba4"),
        ("b5c6", 15, "Разменный вариант (4. Bxc6)"),
    ],

                             
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": [
        ("d2d4", 90, "Французская защита: 2. d4"),
    ],
    "rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq": [
        ("d7d5", 95, "Французская: 2... d5"),
    ],
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq": [
        ("b1c3", 55, "Французская: 3. Nc3 (Винвер/Паульсен)"),
        ("b1d2", 25, "Французская: 3. Nd2 (Вариант Тарраша)"),
        ("e4e5", 20, "Французская: 3. e5 (Система Замкнутая)"),
    ],

                                
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": [
        ("d2d4", 90, "Защита Каро-Канн: 2. d4"),
    ],
    "rnbqkbnr/pp1ppppp/2p5/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq": [
        ("d7d5", 95, "Каро-Канн: 2... d5"),
    ],
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq": [
        ("b1c3", 55, "Каро-Канн: 3. Nc3"),
        ("e4e5", 35, "Каро-Канн: 3. e5 (Атака)"),
        ("e4d5", 10, "Каро-Канн: 3. exd5 (Разменный)"),
    ],

                                
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq": [
        ("g8f6", 55, "Индийские защиты (1... Nf6)"),
        ("d7d5", 40, "Закрытые дебюты (1... d5)"),
        ("e7e6", 5, "Ход 1... e6"),
    ],
               
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq": [
        ("c2c4", 80, "2. c4 (Основной ход)"),
        ("g1f3", 20, "2. Nf3"),
    ],
                        
    "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq": [
        ("b1c3", 55, "3. Nc3 (Нимцович / Новоиндийская)"),
        ("g1f3", 45, "3. Nf3"),
    ],
                                                   
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq": [
        ("b1c3", 75, "3. Nc3 (Староиндийская)"),
        ("g1f3", 25, "3. Nf3"),
    ],
              
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq": [
        ("c2c4", 90, "Ферзевый гамбит (2. c4)"),
        ("g1f3", 10, "2. Nf3"),
    ],
                             
    "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq": [
        ("b1c3", 70, "Отказанный ферзевый: 3. Nc3"),
        ("g1f3", 30, "3. Nf3"),
    ],
                              
    "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq": [
        ("g1f3", 60, "Славянская защита: 3. Nf3"),
        ("b1c3", 40, "Славянская защита: 3. Nc3"),
    ],

                           
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq": [
        ("e7e5", 45, "Английское: 1... e5"),
        ("c7c5", 30, "Симметричное английское (1... c5)"),
        ("g8f6", 25, "1... Nf6"),
    ],
}


def get_opening_move(board):
    """
    Looks up the current board position in the Grandmaster Opening Book.
    Returns (move: chess.Move or None, name: str or None).
    """
    key = _fen_key(board)
    choices = OPENING_BOOK.get(key)
    if not choices:
        return None, None

    moves, weights, names = [], [], []
    for uci_str, weight, name in choices:
        try:
            m = chess.Move.from_uci(uci_str)
            if m in board.legal_moves:
                moves.append(m)
                weights.append(weight)
                names.append(name)
        except Exception:
            pass

    if not moves:
        return None, None

    chosen_idx = random.choices(range(len(moves)), weights=weights, k=1)[0]
    return moves[chosen_idx], names[chosen_idx]
