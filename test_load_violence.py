import torch


class ViolenceDetector:

    def __init__(self):

        print("Loading trained X3D-M violence model...")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load base X3D-M model
        self.model = torch.hub.load(
            "facebookresearch/pytorchvideo",
            "x3d_m",
            pretrained=False
        )

        # Change final layer to 2 classes
        self.model.blocks[5].proj = torch.nn.Linear(
            2048, 2
        )

        # Load trained checkpoint
        checkpoint = torch.load(
            "models/x3d_m_rwf2000_best.pth",
            map_location=self.device,
            weights_only=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        self.num_frames = 32
        self.frame_size = 224

        print("Violence model loaded successfully! ✅")
        print("Device:", self.device)
        print("Frames:", self.num_frames)
        print("Frame size:", self.frame_size)
        print("Best checkpoint epoch:", checkpoint["epoch"])
        print("Validation accuracy:", checkpoint["val_accuracy"])


if __name__ == "__main__":
    detector = ViolenceDetector()
    print("\nModel successfully initialized! 🎉")