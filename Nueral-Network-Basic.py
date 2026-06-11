Nueron_Amount = 100
Output_Amount = 2

import random
import math

Input_Weights = []
for i in range(Output_Amount * 25):
    Total = []
    for j in range(Output_Amount):
        Total.append(random.uniform(-1,1))
    Input_Weights.append(Total)

Input_Intents = []
for i in range(Output_Amount):
    for j in range(25):
        Input_Intents.append(i)

Nuerons = []
for i in range(Nueron_Amount):
    Total = []
    for j in range(Output_Amount):
        Total.append(random.uniform(-1,1))
    Nuerons.append(Total)

Output_Nuerons = []
for i in range(Output_Amount):
    Total = []
    for j in range(Nueron_Amount):
        Total.append(random.uniform(-1,1))
    Output_Nuerons.append(Total)

def Softmax(List):
    Total = 0
    for Number in List:
        Total += math.exp(Number)
    Softmax_Totals = []
    for Number in List:
        Softmax_Totals.append(max(1e-10, math.exp(Number)/Total))
    return Softmax_Totals

lr = 0.01

for epoch in range(1000):
    Input_Number = - 1
    for Input in Input_Weights:
        Input_Number += 1
        Hidden_Layer_Totals = []
        for Nueron in Nuerons:
            Total = 0
            for i in range(Output_Amount):
                Total += Nueron[i] * Input[i]
            Hidden_Layer_Totals.append(max(0,Total))

        Output_Totals = []
        for Output_Nueron in Output_Nuerons:
            Total = 0
            for i in range(Nueron_Amount):
                Total += Output_Nueron[i] * Hidden_Layer_Totals[i]
            Output_Totals.append(Total)

        Softmax_Outputs = Softmax(Output_Totals)
        Loss = -math.log(Softmax_Outputs[Input_Intents[Input_Number]])

        Output_Inaccuracy = []
        for i in range(Output_Amount):
            Output_Inaccuracy.append(Softmax_Outputs[i] - (1 if Input_Intents[Input_Number] == i else 0))

        for j in range(Output_Amount):
            for i in range(Nueron_Amount):
                Output_Nuerons[j][i] -= lr * Output_Inaccuracy[j] * Hidden_Layer_Totals[i]

        Nuerons_Impact = [0] * Nueron_Amount
        for i in range(Nueron_Amount):
            Total = 0
            for j in range(Output_Amount):
                Total += Output_Nuerons[j][i] * Output_Inaccuracy[j]
            Nuerons_Impact[i] = Total

        for i in range(Nueron_Amount):
            for j in range(Output_Amount):
                Nuerons[i][j] -= lr * Nuerons_Impact[i] * Input[j] * (0 if Hidden_Layer_Totals[i] == 0 else 1)
    if round(epoch/10) * 10 == epoch:
        print(epoch/10)
    if round(epoch/100) * 100 == epoch:
        print(f"Loss : {Loss}")
print(Loss)
print(Nuerons)
print(Output_Nuerons)
