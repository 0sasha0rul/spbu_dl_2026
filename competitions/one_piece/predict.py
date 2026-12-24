from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from model import read_image, image_transform, make_encoder, RBFHead, CharacterClassifier

root = Path(__file__).resolve().parent
data_dir = root / "data"
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
torch.set_num_threads(4)
checkpoint = torch.load(root / "model_v2.pt", map_location="cpu", weights_only=True)
encoder = make_encoder(True, root / ".cache/open_clip")
head = RBFHead(checkpoint["head"]["centres"], checkpoint["sigma"])
head.load_state_dict(checkpoint["head"])
model = CharacterClassifier(encoder, head).to(device).eval()
submission = pd.read_csv(data_dir / "submission.csv")
paths = {p.stem: p for p in (data_dir / "splitted/test").iterdir()}
transform = image_transform()


class Images(Dataset):
    def __len__(self):
        return len(submission)

    def __getitem__(self, index):
        return transform(read_image(paths[submission.id.iloc[index]]))


predictions = []
with torch.no_grad():
    for images in DataLoader(Images(), batch_size=16, shuffle=False):
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
submission["label"] = predictions
submission.to_csv(root / "submission_v2.csv", index=False)
print(root / "submission_v2.csv")
