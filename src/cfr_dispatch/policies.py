import numpy as np
import sys

median_triage = 124/60 #one minute between call arrival and Goodsam activation. 124 sec is the median in the goodsam data between phone pickup and first alert
collapse_till_call = 1  #one minute between collapse and call arrival
latest_alert = 12 #no alerts are send out 'latest_alert' minutes after Goodsam activation
default_EMS_time = 12 #minutes from call arrival till ambu-on-scene. includes triage.
chute_time = 2
arrivals_after_EMS_count_as_redundant = True #originally this was false, but added to align with maggie's DP

POLICY_NAMES = ['Send all at time 0', 'Send 0 at time 0', 'Send 1 at time 0', 'Send 2 at time 0', 'Send 3 at time 0', 'Send 4 at time 0',
'Send 5 at time 0', 'Send 6 at time 0', 'Send 7 at time 0', 'Send 8 at time 0', 'Send 9 at time 0', 'Send 10 at time 0',
'Keep 1 active until time 3', 'Keep 2 active until time 3', 'Keep 3 active until time 3', 'Keep 4 active until time 3',
'Keep 5 active until time 3', 'Keep 6 active until time 3', 'Keep 7 active until time 3', 'Keep 8 active until time 3',
'Keep 9 active until time 3', 'Keep 10 active until time 3']


def Waalewijn_model1(tVOL_in_min_sinceGoodsamActivation: int, tEMS_in_min_sinceCallArrival, triage_time = median_triage) -> float:
    if not (tVOL_in_min_sinceGoodsamActivation > 0 ): #catches both negatives and NaNs
        sys.exit(f'Error: callingWaalewijn_model1 with tVOL_in_min_sinceGoodsamActivation = {tVOL_in_min_sinceGoodsamActivation}')
    #the times in waalewijn are measured from collapse, so add the delays:
    tVOL_in_min = tVOL_in_min_sinceGoodsamActivation + triage_time + collapse_till_call
    tEMS_in_min = tEMS_in_min_sinceCallArrival + collapse_till_call # so the 12 becomes 13

    tCPR_in_min = np.minimum(tVOL_in_min, tEMS_in_min)
    survivalProb = 1 / (1 + np.exp(0.04 + 0.3 * tCPR_in_min + 0.14 * (tEMS_in_min - tCPR_in_min)))
    return survivalProb

"""Calculate probibility of survival (Maio et al. (2003))
Args:
    minutesSinceGoodsamActivation(int): the volunteer response time, measured between goodsam activation and start of CPR in minutes
Returns:
    Probability of survival
"""



class PolicyEvaluator():
    list_of_distances =[] #in minutes
    list_of_view_delays = []
    list_of_answers = [] #accept reject or nothing
    triage_time = median_triage #initialize
    EMS_time = default_EMS_time #initialize

    '''
    assumes list_of_distances is sorted
    '''
    def __init__(self,list_of_distances, list_of_view_delays, list_of_answers, sampled_triage_time = median_triage, sampled_EMS_driving_time = -1):
        self.triage_time = sampled_triage_time
        if (sampled_EMS_driving_time == -1 ):
            self.EMS_time = default_EMS_time
        else:
            self.EMS_time = sampled_EMS_driving_time + self.triage_time + chute_time
        sortedDistances = list_of_distances.copy()
        sortedDistances.sort()
        if (sortedDistances != list_of_distances):
            sys.exit('Error: PolicyEvaluator is called with an unsorted list of distances. This is not allowed')
        self.list_of_distances = list_of_distances
        self.list_of_view_delays = list_of_view_delays
        self.list_of_answers = list_of_answers #boolean, where True means accept

    '''
    input: nr of alerts to keep active. stop alerting as soon as someone has accepted
    returns:
        1. P(survival) and
        2. nof redundant arrivals and
        3. nof alerts and
        4. True if patient is reached within 6 minutes (goodsamresponsetime)
    if there are times mentioned, they are always measured since goodsam activation
    '''

    def CountRedundantArrivals(self, goodsam_response_times):
        response_time = self.triage_time + min(goodsam_response_times)
        if arrivals_after_EMS_count_as_redundant:
            if response_time < self.EMS_time:
                return len(goodsam_response_times)-1
            else:
                return len(goodsam_response_times)
        return len(goodsam_response_times)-1

    def Evaluate_keepnalertsactive(self, n):
        return self.Evaluate_keepnalertsactiveuntilt(n,latest_alert)

    def Evaluate_keepnalertsactiveuntilt(self, n, t = latest_alert): #tested and seems to work
        if t > latest_alert:
            sys.exit('Error: Keep n alerts active until t called for t larger than latest_alert.')
        alert_delays = []
        decision_times = []

        if (len(self.list_of_distances) == 0):
            return Waalewijn_model1(99999, self.EMS_time),0,0,False,self.EMS_time

        for i in range(len(self.list_of_distances)):
            if i < n:
                alert_delays.append(0)
                decision_times.append(self.list_of_view_delays[i])
            else:
                timeOfNextDecision = min(decision_times)
                index_of_volunteer_who_answered = np.argmin(decision_times)
                decision_times[index_of_volunteer_who_answered] = float("inf") #make this decision time really large so it won't be chosen again
                if ( timeOfNextDecision > t   or self.list_of_answers[index_of_volunteer_who_answered] ):
                    break#stop alerting as soon as the time threshold has passed, or someone accepts
                else:
                    decision_times.append(timeOfNextDecision+self.list_of_view_delays[i])
                    alert_delays.append(timeOfNextDecision) #when we found out about a decision (reject), we immediately alert the next volunteer


        goodsam_response_times= []
        for i in range(len(alert_delays)):
            if (self.list_of_answers[i] and alert_delays[i]+self.list_of_view_delays[i] <= 15 ): #only take the accepting ones, and don't count those arrivals that press accept >15 mins after system activation (needed to align with DP).
                goodsam_response_times.append(alert_delays[i]+self.list_of_view_delays[i]+self.list_of_distances[i]) #measures duration between goodsam activation and arrival at patient

        if (len(goodsam_response_times)==0):
            return Waalewijn_model1(999999, self.EMS_time),0,len(alert_delays),False,self.EMS_time
        response_time = min(goodsam_response_times)

        n_redundant = self.CountRedundantArrivals(goodsam_response_times)

        return Waalewijn_model1(response_time, self.EMS_time, triage_time=self.triage_time), n_redundant, len(alert_delays), response_time<=5, response_time

    def SomeoneAcceptedBeforeT(self, alert_delays, t):
        for i in range(len(alert_delays)) :
            if (alert_delays[i] + self.list_of_view_delays[i] <= t and self.list_of_answers[i]):
                return True
        return False


    def Evaluate_sendnalertsattime0(self, n):
        goodsam_response_times= []
        for i in range(min(n,len(self.list_of_answers))):
            if (self.list_of_answers[i] and self.list_of_view_delays[i] <= 15 ):  #only take the accepting ones, and don't count those arrivals that press accept >15 mins after system activation (needed to align with DP).
                goodsam_response_times.append(self.list_of_view_delays[i]+self.list_of_distances[i])
        if (len(goodsam_response_times)==0):
            return Waalewijn_model1(99999, self.EMS_time),0,min(n,len(self.list_of_answers)),False,self.EMS_time
        response_time = min(goodsam_response_times)

        n_redundant = self.CountRedundantArrivals(goodsam_response_times)

        return Waalewijn_model1(response_time, self.EMS_time, triage_time=self.triage_time), n_redundant, min(n,len(self.list_of_answers)), response_time<=5, response_time

    def Evaluate_NZ_strategy(self, time_between_batches=1.0): #for medical paper revision we used 1-minute intervals. For HCMS keep using 0.5 minutes!
        alert_delays = []
        decision_times = []

        batch_nr = 0
        batch_size = 3
        time_of_first_accept = float('inf')

        if (len(self.list_of_distances) == 0):
            return Waalewijn_model1(9999999, self.EMS_time),0,0,False,self.EMS_time

        for i in range(len(self.list_of_distances)):
            if i%batch_size ==0:
                batch_nr = batch_nr + 1
                #print('i=',i , ' and batch_nr becomes ',batch_nr)
                current_time = time_between_batches*(batch_nr-1)
            if i < batch_size*batch_nr:
                if (current_time > time_of_first_accept):
                    break
                if ( current_time > latest_alert ):
                    break
                alert_delays.append(current_time)
                decision_times.append(alert_delays[i]+self.list_of_view_delays[i])
                if (self.list_of_answers[i] and decision_times[i] <= time_of_first_accept ):
                    time_of_first_accept = decision_times[i]

        goodsam_response_times= []
        for i in range(len(alert_delays)):
            if (self.list_of_answers[i] and alert_delays[i]+self.list_of_view_delays[i] <= 15 ):  #only take the accepting ones, and don't count those arrivals that press accept >15 mins after system activation (needed to align with DP).
                goodsam_response_times.append(alert_delays[i]+self.list_of_view_delays[i]+self.list_of_distances[i])

        if (len(goodsam_response_times)==0):
            return Waalewijn_model1(99999, self.EMS_time),0,len(alert_delays),False,self.EMS_time
        response_time = min(goodsam_response_times)
        n_redundant = self.CountRedundantArrivals(goodsam_response_times)
        return Waalewijn_model1(response_time, self.EMS_time, triage_time=self.triage_time), n_redundant, len(alert_delays), response_time<=5, response_time



