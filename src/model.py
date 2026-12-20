import clip
import torch

from .retrieval import MODEL


class Encoder:
    def __init__(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.weights = clip.clip._MODELS[MODEL].split("/")[-2]
        self.model, self.prepare = clip.load(MODEL, device="cpu", download_root="cache")
        self.model.eval()

    @torch.inference_mode()
    def images(self, batch):
        return self.model.encode_image(torch.stack(batch)).numpy()

    @torch.inference_mode()
    def text(self, queries):
        tokens = clip.tokenize([q["text"] for q in queries], truncate=True)
        return self.model.encode_text(tokens).numpy()
