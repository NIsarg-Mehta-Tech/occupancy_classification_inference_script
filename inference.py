import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import argparse
import matplotlib.pyplot as plt

# -----------------------------
# 1. Define preprocessing
# -----------------------------
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -----------------------------
# 2. Load model
# -----------------------------
def load_model(weights_path, device, num_classes=2):
    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# -----------------------------
# 3. Prediction function
# -----------------------------
def predict_image(model, image_path, class_names, device):
    img = Image.open(image_path).convert("RGB")
    tensor = image_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        pred_class = torch.argmax(probs).item()

    return img, class_names[pred_class], probs[pred_class].item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Occupancy Inference Script")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights (.pth)")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = ["empty", "full"]

    # Load model
    model = load_model(args.weights, device, num_classes=len(class_names))

    # Predict
    img, pred_class, prob = predict_image(model, args.image, class_names, device)

    print(f"Predicted Class: {pred_class} ({prob*100:.2f}%)")

    # Show image with prediction
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted: {pred_class} ({prob*100:.2f}%)", fontsize=14)
    plt.show()
