import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_DIM = 5
OUTPUT_DIM = 1

MAX_LAYERS = 4
NEURONS = [32, 128]
ACTS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "elu": nn.ELU
}

POP_SIZE = 12
GENERATIONS = 15
MUTATION_RATE = 0.25

EPOCHS = 100
LR = 1e-3
LAMBDA = 0.3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_model(genome):
    layers = []
    in_dim = INPUT_DIM

    for neurons, act in genome:
        layers.append(nn.Linear(in_dim, neurons))
        layers.append(ACTS[act]())
        in_dim = neurons

    layers.append(nn.Linear(in_dim, OUTPUT_DIM))
    return nn.Sequential(*layers)

def soft_constraint_penalty(X, y_pred):
    sums = X.sum(dim=1)
    violation = torch.clamp(sums - 8.0, min=0.0)
    return torch.mean(violation ** 2)


def evaluate(genome, X_train, y_train, X_val, y_val):
    model = build_model(genome).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    mse = nn.MSELoss()

    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        pred = model(X_train)
        loss = mse(pred, y_train)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_mse = mse(val_pred, y_val)
        penalty = soft_constraint_penalty(X_val, val_pred)

    return val_mse.item() + LAMBDA * penalty.item()


def random_genome():
    layers = random.randint(1, MAX_LAYERS)
    return [(random.choice(NEURONS), random.choice(list(ACTS))) for _ in range(layers)]

def mutate(genome):
    genome = genome.copy()

    if random.random() < 0.5 and len(genome) < MAX_LAYERS:
        genome.append((random.choice(NEURONS), random.choice(list(ACTS))))
    elif len(genome) > 1:
        i = random.randrange(len(genome))
        genome[i] = (random.choice(NEURONS), random.choice(list(ACTS)))

    return genome

def crossover(a, b):
    cut = min(len(a), len(b)) // 2
    return a[:cut] + b[cut:]

def genetic_nas(X_train, y_train, X_val, y_val):
    population = [random_genome() for _ in range(POP_SIZE)]

    for gen in range(GENERATIONS):
        scored = []

        for g in population:
            fitness = evaluate(g, X_train, y_train, X_val, y_val)
            scored.append((fitness, g))

        scored.sort(key=lambda x: x[0])
        population = [g for _, g in scored[:POP_SIZE // 2]]

        print(f"Gen {gen+1}, Best fitness: {scored[0][0]:.4f}, Arch: {scored[0][1]}")

        while len(population) < POP_SIZE:
            p1, p2 = random.sample(population[:4], 2)
            child = crossover(p1, p2)
            if random.random() < MUTATION_RATE:
                child = mutate(child)
            population.append(child)

    return scored[0]

X = np.random.rand(500, 5)
y = np.random.uniform(160, 180, size=(500, 1))

X = StandardScaler().fit_transform(X)

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2)

X_tr = torch.tensor(X_tr, dtype=torch.float32).to(DEVICE)
y_tr = torch.tensor(y_tr, dtype=torch.float32).to(DEVICE)
X_va = torch.tensor(X_va, dtype=torch.float32).to(DEVICE)
y_va = torch.tensor(y_va, dtype=torch.float32).to(DEVICE)

best_fitness, best_arch = genetic_nas(X_tr, y_tr, X_va, y_va)

print("\nFinal Best Arch")
print(best_arch)
print("Fitness:", best_fitness)

