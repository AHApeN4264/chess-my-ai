import torch
import chess
from model.features import board_to_tensor, batch_boards_to_tensor

CP_SCALE = 600


class NeuralEvaluator:
    def __init__(self, model, device="cpu", use_fp16=False):
        self.model = model
        self.device = device
        self.use_fp16 = use_fp16 and device == "cuda"
        self.model.eval()
        if self.use_fp16:
            self.model.half()

    @torch.no_grad()
    def evaluate(self, board):
        if board.is_checkmate():
            from config import MATE_SCORE
            return -MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        tensor = board_to_tensor(board, device=self.device)
        tensor = tensor.unsqueeze(0)
        if self.use_fp16:
            tensor = tensor.half()
        value = self.model(tensor)
        score = float(value.item())
        return int(score * CP_SCALE)

    @torch.no_grad()
    def evaluate_cautious(self, board):
        """Evaluate with cautious mode - reduces hallucinations and risky moves."""
        if hasattr(self.model, 'evaluate_cautious'):
            tensor = board_to_tensor(board, device=self.device)
            tensor = tensor.unsqueeze(0)
            if self.use_fp16:
                tensor = tensor.half()
            value = self.model.evaluate_cautious(tensor)
            score = float(value.item())
            return int(score * CP_SCALE)
        return self.evaluate(board)

    @torch.no_grad()
    def evaluate_batch(self, boards):
        if len(boards) == 0:
            return []
        tensor = batch_boards_to_tensor(boards, device=self.device)
        if self.use_fp16:
            tensor = tensor.half()
        values = self.model(tensor)
        values = values.float().cpu().numpy()
        return [int(v * CP_SCALE) for v in values]

    @torch.no_grad()
    def evaluate_batch_autocast(self, boards):
        if len(boards) == 0:
            return []
        tensor = batch_boards_to_tensor(boards, device=self.device)
        if self.device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                values = self.model(tensor)
        else:
            values = self.model(tensor)
        values = values.float().cpu().numpy()
        return [int(v * CP_SCALE) for v in values]


def terminal_score(board, ply):
    from config import MATE_SCORE, DRAW_SCORE
    if board.is_checkmate():
        return -(MATE_SCORE - ply)
    return DRAW_SCORE
