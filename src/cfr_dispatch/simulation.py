from .config import ExperimentConfig

import numpy as np
np.set_printoptions(legacy='1.25')
import pandas as pd
import random
import csv
from .policies import PolicyEvaluator, default_EMS_time, POLICY_NAMES
from .config import DATA_DIR, GENERATED_DIR
import sys
ResponseTimeAsObjective = False # if False, survival is used.

includeDPInSimulation = False  # retained for compatibility; DP code is excluded
acceptProb = 0.14 #  0.179
AlterDataToChangeTheAcceptanceRate = False #if true, the data is still used to create the correct relation between viewtime and accept, but we end up with the probability acceptProb above

redundant_arrival_penalty = 0.01  #0.01 for survival, 2 for response time
alert_penalty = 0.0000 #0.0001
dispatch_radius_in_kms = 1
pace_in_min_km = 10 #= 6 km/h
signup_rate = 0.001

fix_n_volunteers_at_expected_value = False # then you always see exactly the expected nr of volunteers in the ball
volunteer_density_au_dependent = True

policy_names = POLICY_NAMES + ["NZ current"]
nrOfPolicies = len(policy_names)

Bootstrap_triage_time = True
truncate_triage_time = 10
triage_delay_file = pd.read_csv(DATA_DIR / 'triage_delays.csv')
defaultTriage = 124

EMStime_sampled_JEMSS = False # True = known at decision time . False = deterministic at default EMS in Policies.py which is 12
EMS_travel_time_file = pd.read_csv(DATA_DIR / 'ambu_travel_times.csv')
EMS_busy_fraction = 0.3


def GetVolunteerWalkingTimesPoisson(
        density_of_volunteers,
        config):

    expected_n_volunteers_in_ball = (
        density_of_volunteers
        * np.pi
        * dispatch_radius_in_kms**2
    )

    n = np.random.poisson(
        expected_n_volunteers_in_ball
    )

    if config.fix_n_volunteers_at_expected_value:
        n = int(round(expected_n_volunteers_in_ball))

    distances = []
    walking_times = []

    while len(distances) < n:

        coordinates_vol = np.random.uniform(
            -1,
            1,
            size=2
        )

        coordinates_patient = np.array([0, 0])

        dist = np.linalg.norm(
            coordinates_vol - coordinates_patient
        )

        if dist <= 1:

            distances.append(round(dist, 4))

            walking_times.append(
                dist * pace_in_min_km
            )

    walking_times = list(walking_times)
    walking_times.sort()

    return walking_times

def GetTriageTime(config):

    if config.bootstrap_triage_time:

        while True:

            sample = triage_delay_file.sample(
                n=1
            )

            minutes = sample[
                "triage_delay_in_mins"
            ].to_numpy()[0]

            if (
                minutes
                <= config.truncate_triage_time
            ):
                return minutes

    return defaultTriage / 60

def GetEMSDrivingTimeForAreaUnit(
        area_unit,
        config):

    if config.deterministic_ems:
        return -1

    rank_of_ems = np.random.geometric(
        1 - config.ems_busy_fraction
    )

    return EMS_travel_time_file[
        str(area_unit)
    ].values[rank_of_ems - 1]

   

def Simulate(n1,n2,config=None,dataset_name="training"):
    if config is None:
    	config = ExperimentConfig()
    output = 'AU;n;triage;EMS;walkingtimes;optpolicy;objectives;survival;redundant;nofalerts;responsetime\n'
    if config.response_time_objective:
        print(f'Determine optimal policy for {n1} calls based on {n2} simulations.' +
            f' the objective is to minimize the expected response time' +
            f' minus {config.redundant_arrival_penalty} times the number of redundant arrivals' +
            f' minus {config.alert_penalty} times the number of alerts.')
    else:
        print(f'Determine optimal policy for {n1} calls based on {n2} simulations.' +
            f' the objective is to maximize the survival probability' +
            f' minus {config.redundant_arrival_penalty} times the number of redundant arrivals' +
            f' minus {config.alert_penalty} times the number of alerts.')
    PrintPolicyDescriptions()

    # df_cases = pd.read_csv('OutputFiles/new_result/case_info_training_low.csv')
    # list_of_triage = np.array(df_cases['triage'])/60
    # list_of_list_of_distances = list(df_cases['vol_dist'])
    # list_of_view_times_from_data, list_of_answers_from_data = ReadViewTimesFromFile()

    # countBest = [0]*nrOfPolicies

    list_of_view_times_from_data, list_of_answers_from_data = ReadViewTimesFromFile(False)

    area_units,population_density_per_area_unit,normalized_lambda_per_area_unit, population_density_auckland = ReadAreaUnit()
    list_of_list_of_distances =[]

    countBest = [0]*nrOfPolicies
    countBestPerAreaUnit = [[0]*nrOfPolicies for i in range(len(area_units))]


    for i in range(0,n1):
        # list_of_distances = list_of_list_of_distances[i].replace('\n', '')
        # list_of_distances = list_of_distances[1:-1].split('. ')
        # list_of_distances = [float(x)/60 for x in list_of_distances]
        # # triageTime= GetTriageTime()

        # triageTime = list_of_triage[i]

        if i % 50 == 0:
            print(i)
        areaUnitID = -1
        if config.volunteer_density_au_dependent:
            areaUnitID = int(np.random.choice(a = range(len(area_units)), p = normalized_lambda_per_area_unit))
            #areaUnitID = 53        # Low: 523112, Highbrook Park
            #areaUnitID = 275        # Medium: 525420, Papakura North
            #areaUnitID = 31        # High: 523112, CBD
            volunteer_density = population_density_per_area_unit[areaUnitID]*config.signup_rate
        else:
            volunteer_density = population_density_auckland*config.signup_rate

        list_of_distances = GetVolunteerWalkingTimesPoisson(volunteer_density, config)
        #list_of_distances = GetVolunteerDistancesPoisson(density_per_area_unit[areaUnitID])
        list_of_list_of_distances.append(list_of_distances)

        triageTime= GetTriageTime(config)
        EMSDrivingTime = GetEMSDrivingTimeForAreaUnit(area_units[areaUnitID], config)

        print('\n\nInstance', i)
        print('Distances:', list_of_distances)
        print('Triage:', triageTime)

        bestPolicy, printStr = SimulateSingleIncident(n2, list_of_distances, list_of_view_times_from_data, list_of_answers_from_data, area_units[areaUnitID], triageTime, EMSDrivingTime,config)
        output = output + printStr + '\n'

        countBestPerAreaUnit[areaUnitID][bestPolicy] += 1
        countBest[bestPolicy] += 1

        print('Best policy:', bestPolicy)

    print(countBest)

    output_dir = GENERATED_DIR / dataset_name

    output_dir.mkdir(parents=True,exist_ok=True)

    if config.deterministic_ems:
        ems_label = f"EMS{config.deterministic_ems_time:g}"
    else:
        ems_label = "EMSsampled"

    volunteer_label = (
        "fixedvol"
        if config.fix_n_volunteers_at_expected_value
        else "poissonvol"
    )

    filename = (
        f"{dataset_name}_"
        f"{ems_label}_"
        f"acc{config.acceptance_probability:g}_"
        f"{volunteer_label}.txt"
    )

    with open(output_dir / filename, "w") as f:
    #with open(f'OutputFiles/new_result/Test - EMS {default_EMS_time} - Acc {config.acceptance_probability} - low.txt', 'w') as f:
        f.write(output)

def SimulateSingleIncident(n2, list_of_distances, list_of_view_times_from_data, list_of_answers_from_data, areaUnitID, triageTime, EMSDrivingTime, config):
    '''
    EMSDrivingTime does not contain
    '''
    #print(f'Determine optimal policy for a single incident based on {n2} simulations.' +
    #    f' the objective is to maximize the survival probability' +
    #    f' minus {config.redundant_arrival_penalty} times the number of redundant arrivals' +
    #    f' minus {config.alert_penalty} times the number of alerts.' +
    #    f' incident: {list_of_distances}')

    result1 = np.zeros((nrOfPolicies,n2)) #indexed p,i,j  #survival
    result2 = np.zeros((nrOfPolicies,n2))  #redundant arrivals
    result3 = np.zeros((nrOfPolicies,n2))  #alerts
    result4 = np.zeros((nrOfPolicies,n2))  #probability goodsamresponsetime <= 5 minutes measured from call initiation (equivalent 6 mins measured from collapse)
    result5 = np.zeros((nrOfPolicies,n2))  #goodsamresponsetime in minutes measured from call initiation (1 min different from collapse)

    for j in range(n2):
        list_of_view_times,list_of_answers = GetViewTimesAndResponses(list_of_distances,list_of_view_times_from_data, list_of_answers_from_data,config)
        PE = PolicyEvaluator(list_of_distances,list_of_view_times,list_of_answers, triageTime, EMSDrivingTime)

        res1,res2,res3,res4,res5= PE.Evaluate_sendnalertsattime0(len(list_of_distances))
        result1[0][j] = res1
        result2[0][j] = res2
        result3[0][j] = res3
        result4[0][j] = res4
        result5[0][j] = res5

        for p in range(1,12):#first policy is 'send no alerts'
            res1,res2,res3,res4,res5= PE.Evaluate_sendnalertsattime0(p-1)
            result1[p][j] = res1
            result2[p][j] = res2
            result3[p][j] = res3
            result4[p][j] = res4
            result5[p][j] = res5

        for p in range(12,22):
            res1,res2,res3,res4,res5=PE.Evaluate_keepnalertsactiveuntilt(p-11, 3)
            result1[p][j] = res1
            result2[p][j] = res2
            result3[p][j] = res3
            result4[p][j] = res4
            result5[p][j] = res5

        for p in range(22,23):
            res1,res2,res3,res4,res5=PE.Evaluate_NZ_strategy(0.5)
            result1[p][j] = res1
            result2[p][j] = res2
            result3[p][j] = res3
            result4[p][j] = res4
            result5[p][j] = res5

    avgResultPerPolicy1 = np.zeros((nrOfPolicies))
    avgResultPerPolicy2 = np.zeros((nrOfPolicies))
    avgResultPerPolicy3 = np.zeros((nrOfPolicies))
    avgResultPerPolicy4 = np.zeros((nrOfPolicies))
    avgResultPerPolicy5 = np.zeros((nrOfPolicies))
    tradeoffScorePerPolicy = np.zeros((nrOfPolicies))


    for p in range(nrOfPolicies):
        avgResultPerPolicy1[p] = np.average(result1[p])
        avgResultPerPolicy2[p] = np.average(result2[p])
        avgResultPerPolicy3[p] = np.average(result3[p])
        avgResultPerPolicy4[p] = np.average(result4[p]) #taking the average of a boolean array actually works and gives a floating point number :)
        avgResultPerPolicy5[p] = np.average(result5[p])

        if config.response_time_objective: #response time
            tradeoffScorePerPolicy[p] = avgResultPerPolicy5[p]+config.redundant_arrival_penalty*avgResultPerPolicy2[p]+config.alert_penalty*avgResultPerPolicy3[p]
        else : #survival
            tradeoffScorePerPolicy[p] = avgResultPerPolicy1[p]-config.redundant_arrival_penalty*avgResultPerPolicy2[p]-config.alert_penalty*avgResultPerPolicy3[p]

        print('Policy:', policy_names[p], avgResultPerPolicy1[p], avgResultPerPolicy2[p], avgResultPerPolicy3[p], avgResultPerPolicy4[p], avgResultPerPolicy5[p])

    printString = str(areaUnitID) + ';' + str(len(list_of_distances)) + ';' + str(triageTime) + ';' + str(EMSDrivingTime) + ';' + str(list_of_distances)

    best_policy = determineBestPolicy(tradeoffScorePerPolicy,config)
    printString += ";" + str(best_policy)

    #print(list_of_distances,current_best, policyFromTree)

    printString += '; [' + ",".join(map(str,tradeoffScorePerPolicy)) + ']' #tradeoff
    printString += '; [' + ",".join(map(str,avgResultPerPolicy1)) + ']' #survival
    printString += '; [' + ",".join(map(str,avgResultPerPolicy2)) + ']' #nRedundant
    printString += '; [' + ",".join(map(str,avgResultPerPolicy3)) + ']' #nAlerts
    printString += '; [' + ",".join(map(str,avgResultPerPolicy5)) + ']' #responseTime

    # print(printString)

    return best_policy, printString


def determineBestPolicy(tradeoffScorePerPolicy, config):

    current_best = -1
    if config.response_time_objective:
        current_best_tradeoff = float('inf') #we measure the tradeoff between mean response time and a penalty

        for p in range(nrOfPolicies-1): #-1 because we never want to return NZ current policy
            tradeoff_value = tradeoffScorePerPolicy[p]

            if tradeoff_value < current_best_tradeoff: #if equal, it chooses the lowest policy nr
                current_best = p
                current_best_tradeoff = tradeoff_value
    else:
        current_best_tradeoff = float('-inf') #we measure the tradeoff between survival and a penalty

        for p in range(nrOfPolicies-1): #-1 because we never want to return NZ current policy
            tradeoff_value = tradeoffScorePerPolicy[p]

            if tradeoff_value > current_best_tradeoff: #if equal, it chooses the lowest policy nr
                current_best = p
                current_best_tradeoff = tradeoff_value
    return current_best

'''
Returns two vectors: list_of_view_times and list_of_view_answers
'''
def ReadViewTimesFromFile(exponential=True):
    if exponential:
        df = pd.read_csv('InputFiles/view_times_exp_low.csv')
        list_of_answers_from_data = list(df['answer'])
        list_of_view_times_from_data = list(np.array(df['time_diff']) / 60)
        return list_of_view_times_from_data, list_of_answers_from_data
    
    else:

        list_of_view_times_from_data = []
        list_of_answers_from_data = []

        with open(
            DATA_DIR / "new_view_times.csv"
        ) as csv_file:

            csv_reader = csv.DictReader(
                csv_file
            )

            ignored_lines = 0
            count_accepted = 0

            for row in csv_reader:

                if row["time_diff"] == "":
                    time_in_minutes = float("inf")
                else:
                    time_in_minutes = (
                        float(row["time_diff"])
                        / 60
                    )

                if not time_in_minutes > 0:

                    ignored_lines += 1
                    continue

                list_of_view_times_from_data.append(
                    time_in_minutes
                )

                accepted = (
                    row["answer"] == "accepted"
                )

                list_of_answers_from_data.append(
                    accepted
                )

                if accepted:
                    count_accepted += 1

        print(
            f"Processed "
            f"{len(list_of_answers_from_data)} "
            f"records while reading "
            f"view time data."
        )

        print(
            f"Ignored "
            f"{ignored_lines} records."
        )

        print(
            f"Acceptance probability: "
            f"{count_accepted / len(list_of_answers_from_data)}."
        )

        print(
            f"Average view time: "
            f"{np.average(list_of_view_times_from_data)}."
        )

        return (
            list_of_view_times_from_data,
            list_of_answers_from_data
        )       

'''
Returns three vectors: names_of_area_units, density_per_area_unit, lambda_per_area_unit
'''
def ReadAreaUnit():
    names_of_area_units =[]
    population_density_per_area_unit = []
    lambda_per_area_unit = []
    with open(DATA_DIR / 'area_unit_densities.csv') as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count == 0:
                #print(f'Column names are {", ".join(row)}')
                line_count += 1
            else:
                #print(f'\tAfter time {row[4]} the answer is {row[3]}.')
                names_of_area_units.append(row[0])
                population_density_per_area_unit.append(float(row[1]))
                lambda_per_area_unit.append(float(row[2]))
                line_count += 1

        print(f'Processed {line_count} lines while reading area unit data.')

    normalized_lambda_per_area_unit = []
    for i in lambda_per_area_unit:
        normalized_lambda_per_area_unit.append(i/sum(lambda_per_area_unit))

    population_density_auckland = 2190 #inh/km2, based on Github/CFRrecruitment/data/inputFiles/estimate_incident_rate.csv

    return names_of_area_units, population_density_per_area_unit, normalized_lambda_per_area_unit, population_density_auckland

def GetViewTimesAndResponses(
        list_of_distances,
        list_of_view_times_from_data,
        list_of_answers_from_data,
        config,
        fromData=True):

    list_of_view_times = []
    list_of_answers = []

    for _ in range(len(list_of_distances)):

        if fromData:

            if AlterDataToChangeTheAcceptanceRate:

                should_be_accept = (
                    np.random.uniform(0, 1)
                    < config.acceptance_probability
                )

                done = False

                while not done:

                    idx = random.randint(
                        0,
                        len(
                            list_of_view_times_from_data
                        ) - 1
                    )

                    done = (
                        list_of_answers_from_data[idx]
                        == should_be_accept
                    )

                list_of_view_times.append(
                    list_of_view_times_from_data[idx]
                )

                list_of_answers.append(
                    list_of_answers_from_data[idx]
                )

            else:

                idx = random.randint(
                    0,
                    len(
                        list_of_view_times_from_data
                    ) - 1
                )

                list_of_view_times.append(
                    list_of_view_times_from_data[idx]
                )

                list_of_answers.append(
                    list_of_answers_from_data[idx]
                )

        else:

            vt = np.random.exponential(
                scale=0.6
            )

            list_of_view_times.append(vt)

            accept = (
                random.random()
                < config.acceptance_probability
            )

            list_of_answers.append(
                accept
            )

    return (
        list_of_view_times,
        list_of_answers
    )

def PrintPolicyDescriptions():
    print(f'Policy 0: Send all at time 0')
    for p in range(1,12):
        print(f'Policy {p}: Send {p-1} at time 0')
    for p in range(12,22):
        print(f'Policy {p}: Keep {p-11} active until time 3')
    for p in range(22,23):
        print(f'Policy {p}: DP')
    for p in range(23,24):
        print(f'Policy {p}: NZ current strategy (batches of 3 with 30-sec intervals)')


