import random
from evolutie_diferentiala import evolutie_diferentiala
from simulator import readRequests, normalizeWeights, fitness, simulate, calculate_metrics

requests = readRequests("requests.csv")
rng = random.Random(3)
random_values = []
for i in range(len(requests)):
    random_values.append(rng.random())
nr_servers = 6
individuals = 40
generations = 100
F = 0.8
CR = 0.9
limite = [(0.0, 1.0)] * nr_servers

def evaluate(weights):
    return fitness(weights, requests, random_values)

best_weights, best_fitness = evolutie_diferentiala(evaluate,limite,individuals,generations,F,CR,seed=3)
best_weights = normalizeWeights(best_weights)

print("Distribution:")
for i in range(len(best_weights)):
    print(f"Server {i + 1}: {best_weights[i] * 100:.2f}%")
print(f"Fitness: {best_fitness:.4f}")
print(f"Cost: {-best_fitness:.4f}")

servers, reject, waiting_times = simulate(best_weights, requests, random_values)
utils, imbalance, rejection_rate, average_waiting = calculate_metrics(servers, reject, waiting_times, requests)
print("\nServer utilization:")
for i in range(len(utils)):
    print(f"Server {i + 1}: {utils[i] * 100:.2f}%")

print(f"\nTotal requests: {len(requests)}")
print(f"Accepted requests: {len(waiting_times)}")
print(f"Rejected requests: {reject}")
print(f"Rejection rate: {rejection_rate * 100:.2f}%")
print(f"Average waiting time: {average_waiting:.2f} ms")
print(f"Imbalance: {imbalance:.4f}")