import flwr as fl
import torch
from ultralytics import YOLO
import numpy as np

# Load pretrained YOLO model (small; will download if not present)
model = YOLO("yolov8n.pt")

class SmartVisionClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        # Return model parameters as a list of NumPy arrays
        return [val.cpu().detach().numpy() for val in model.model.parameters()]

    def fit(self, parameters, config):
        # Set model parameters
        for param, new_param in zip(model.model.parameters(), parameters):
            param.data = torch.tensor(new_param, dtype=param.data.dtype)
        # Fake local training (for demo) - in real setup you'd run epochs here
        print("Training locally for 1 epoch (simulated)...")
        # Return updated parameters and number of examples (simulated)
        return self.get_parameters(config), 1, {}

    def evaluate(self, parameters, config):
        # Evaluation is simulated for demo
        return 0.1, 1, {"accuracy": 0.9}


if __name__ == "__main__":
    print("📡 Starting SmartVisionX FL client and connecting to server at 0.0.0.0:8080")
    fl.client.start_numpy_client(server_address="0.0.0.0:8080", client=SmartVisionClient())
