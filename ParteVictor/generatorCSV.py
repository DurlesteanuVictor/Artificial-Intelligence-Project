import csv
import random

random.seed(3)

req= 5000
arrival_time = 0.0

with open("requests.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["request_id","arrival_time","processing_time"])

    for i in range(req):
        if i % 1000 >= 800:
            interval = random.expovariate(1 / 6)
        else:
            interval = random.expovariate(1 / 20)
        arrival_time += interval
        processing_time = random.uniform(30, 180)
        writer.writerow([i+1,round(arrival_time, 3),round(processing_time, 3)])