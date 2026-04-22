import torch
import numpy as np
from model import CNN
from dataset import get_dataloaders, CLASSES


def evaluate_model(model_path='../models/best_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _, test_loader = get_dataloaders(batch_size=64, augment=False)

    model = CNN(num_classes=10).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            for i in range(len(labels)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == labels[i]).item()
                class_total[label] += 1

    print(f"\nOverall Accuracy: {100.*correct/total:.2f}%")
    print("\nPer-class Accuracy:")
    for i, cls in enumerate(CLASSES):
        acc = 100. * class_correct[i] / class_total[i]
        print(f"  {cls:12s}: {acc:.1f}%")


if __name__ == '__main__':
    evaluate_model()