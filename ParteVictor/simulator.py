import csv
import math

class Server:
    def __init__(self, speed, queue_capacity):
        self.speed = speed
        self.queue_capacity = queue_capacity
        self.queue = []
        self.busy_time = 0.0
    def processRequest(self, arrival_time, processing_time):
        while self.queue and self.queue[0] <= arrival_time:
            self.queue.pop(0)

        if len(self.queue) >= self.queue_capacity + 1:
            return None
        duration = processing_time / self.speed
        self.busy_time += duration
        if len(self.queue) == 0:
            start_time = arrival_time
        else: 
            start_time = self.queue[-1]
        finish_time = start_time + duration
        waiting_time = start_time - arrival_time
        self.queue.append(finish_time)
        return waiting_time


def createServers():
    return [Server(0.8, 5),Server(1.0, 8),Server(1.3, 10),Server(1.6, 15),Server(2.0, 20),Server(2.5, 25)]

def readRequests(filename):
    requests = []
    with open(filename, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            requests.append((float(row["arrival_time"]),float(row["processing_time"])))
    return requests

def normalizeWeights(weights):
    positive_weights = []
    for weight in weights:
        positive_weights.append(max(0.0, weight))
    total = sum(positive_weights)
    if total == 0:
        return [1 / len(weights)] * len(weights)
    normalized_weights = []
    for weight in positive_weights:
        normalized_weights.append(weight / total)
    return normalized_weights

def selectServer(weights, random_value):
    cumulative = 0.0
    for i in range(len(weights)):
        cumulative += weights[i]
        if random_value < cumulative:
            return i
    return len(weights) - 1

def simulate(weights, requests, random_values):
    servers = createServers()
    weights = normalizeWeights(weights)
    reject = 0
    waiting_times=[]

    for i in range(len(requests)):
        arrival_time, processing_time = requests[i]
        index_server = selectServer(weights, random_values[i])
        server = servers[index_server]
        waiting_time = server.processRequest(arrival_time, processing_time)
        if waiting_time is None:
            reject+=1
        else:
            waiting_times.append(waiting_time)
    return servers, reject, waiting_times

def calculate_util(servers, simulation_time):
    utils = []
    for server in servers:
        util = server.busy_time / simulation_time
        utils.append(util)
    return utils
def calculate_imbalance(utils):
    n = len(utils)
    mean = sum(utils) / n
    variance = 0.0
    for util in utils:
        variance += (util - mean) ** 2
    variance = variance / n
    return math.sqrt(variance)

def calculate_metrics(servers, reject, waiting_times, requests):
    simulation_time = requests[-1][0]
    for server in servers:
        if len(server.queue) > 0:
            simulation_time = max(simulation_time, server.queue[-1])

    utils = calculate_util(servers, simulation_time)
    rejection_rate = reject / len(requests)
    imbalance = calculate_imbalance(utils)
    if len(waiting_times) > 0:
        average_waiting = sum(waiting_times) / len(waiting_times)
    else:
        average_waiting = 0.0

    return utils, imbalance, rejection_rate, average_waiting
def fitness(weights, requests, random_values):
    servers, reject, waiting_times = simulate(weights, requests, random_values)
    metrics = calculate_metrics(servers, reject, waiting_times, requests)
    rejection_rate = metrics[2]
    average_waiting = metrics[3]
    imbalance = metrics[1]

    norm_waiting = average_waiting / 100
    cost = 10 * rejection_rate + 2 * norm_waiting + imbalance

    return -cost
