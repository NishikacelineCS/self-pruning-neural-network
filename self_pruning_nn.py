import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

# ------------------ DATASET ------------------

transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)


# ------------------ MODEL ------------------

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

class PrunableNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = PrunableNN()

# ------------------ LOSS ------------------

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
lambda_sparse = 0.1

def compute_sparsity_loss(model):
    loss = 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            gates = torch.sigmoid(m.gate_scores)
            loss += torch.sum(gates)
    return loss

# ------------------ TRAINING ------------------

num_epochs = 5

for epoch in range(num_epochs):
    total_loss = 0

    for images, labels in train_loader:
        outputs = model(images)
        ce_loss = criterion(outputs, labels)
        sp_loss = compute_sparsity_loss(model)

        loss = ce_loss + lambda_sparse * sp_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss:.2f}")

# ------------------ EVALUATION ------------------

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, pred = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")

# ------------------ SPARSITY ------------------

total_w = 0
pruned_w = 0

for m in model.modules():
    if isinstance(m, PrunableLinear):
        gates = torch.sigmoid(m.gate_scores)
        total_w += gates.numel()
        pruned_w += (gates < 0.01).sum().item()

sparsity = 100 * pruned_w / total_w
print(f"Sparsity Level: {sparsity:.2f}%")

import matplotlib.pyplot as plt

all_gates = []

for m in model.modules():
    if isinstance(m, PrunableLinear):
        gates = torch.sigmoid(m.gate_scores).detach().cpu().numpy().flatten()
        all_gates.extend(gates)

plt.hist(all_gates, bins=50)
plt.title("Gate Value Distribution")
plt.xlabel("Gate Value")
plt.ylabel("Frequency")
plt.savefig("gate_distribution.png")
plt.show()