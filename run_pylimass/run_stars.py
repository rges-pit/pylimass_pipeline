import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from pyLIMA.pyLIMASS import SourceLensProbabilities
from pyLIMA.priors.parameters_priors import NormalDistribution
from astropy.time import Time
import sklearn.mixture as skmix
from scipy.stats import truncnorm
import datetime
import multiprocessing
import logging

#import smplotlib #preferred plot-styles, comment out if you don't use this style.

import pdb

#----------------------------------
#Load all simualted events as array:
#----------------------------------

GULLS_seed = '555'
data = np.genfromtxt('../prep_pylimass/gbtds_events_1mearth_seed'+GULLS_seed+'_stars.dat')

'''
Column headers for the data array are:
0.  d['ra_deg'],
1.  d['dec_deg'],
2.  d['Source_Z087'],
3.  d['Source_W146'],
4.  d['Source_K213'],
5.  d['Lens_Z087'],
6.  d['Lens_W146'],
7.  d['Lens_K213'],
8.  d['Source_A_Ks'],
9.  d['Source_Dist'],
10. d['Lens_Mass'],
11. d['Lens_Dist'],
12. d['murel_helio_alpha'],
13. d['murel_helio_delta'],
14. d['piEE'],
15. d['ObsGroup_3_piEE_err']
16. d['piEN'],
17. d['ObsGroup_3_piEN_err']
18. d['rho'],
19. d['ObsGroup_3_log_rs_err']
20. d['tE_helio'],
21. d['ObsGroup_3_log_tE_err']
22. d['t0lens1'],
23. d['ObsGroup_3_t0_err']
24. d['EventID'],
25. d['Field'],
26. d['gal_l'],
27. d['gal_b'],
28. d['murel_helio'],
29. d['elong_emurel_helio_Z087'],
30. d['elong_emurel_helio_W146'],
31. d['elong_emurel_helio_K213'],
32. d['cdcs_emurel_helio_W146Z087'],
33. d['cdcs_emurel_helio_W146K213'],
34. d['cdcs_emurel_helio_Z087K213']
35. d['Source_F087_err']
36. d['Source_F146_err']
37. d['Source_F213_err']
38. d['Lens_F087_err']
39. d['Lens_F146_err']
40. d['Lens_F213_err']
41. d['Planet_q']
42. d['ObsGroup_3_log_q_err']
'''

#First define the plotting function.
def plot_2d_sigmas(mat_ax, params1, params2, bins=50, eps=0.25, x_range=None, y_range=None):
    if x_range is None:
        rangex = [params1.min() * (1 - eps), params1.max() * (1 + eps)]
    else:
        rangex = x_range

    if y_range is None:
        rangey = [params2.min() * (1 - eps), params2.max() * (1 + eps)]
    else:
        rangey = y_range

    hist = np.histogram2d(params1, params2, bins=bins, range=[rangex, rangey])
    x_center = hist[1][:-1] + np.diff(hist[1]) / 2
    y_center = hist[2][:-1] + np.diff(hist[2]) / 2

    xx, yy = np.meshgrid(x_center, y_center)
    import scipy.ndimage as snd
    hist_to_plot = snd.gaussian_filter(hist[0], 1).T

    order = np.argsort(hist_to_plot.flat)
    sorted_cumsum = np.cumsum(hist_to_plot.flat[order])

    levels = []
    for sig in [0.390,0.8646,0.9888][::-1]:
        mask = sorted_cumsum < (1 - sig) * sorted_cumsum[-1]
        filtered = hist_to_plot.ravel()[order][mask]
        if filtered.size > 0:
            levels.append(filtered[-1])
        else:
            print(f"Warning: No data left after applying mask; skipping this sigma level {sig}.")
            continue

    #Check if we have valid levels to plot contours:
    if len(levels) < 2:
        print("Skipping contour plot: Not enough levels to plot (need at least 2).")
        mat_ax.set_title("Not enough data for contour levels")
        mat_ax.set_xlabel(r'$D_L$')
        mat_ax.set_ylabel(r'$M_L$')
        return

    mat_ax.contourf(xx, yy, hist_to_plot, levels=levels, cmap='Blues', extend='max')
    mat_ax.contour(xx, yy, hist_to_plot, levels=levels,
                   linestyles=['dotted', 'dashdot', 'dashed', 'solid'],
                   colors='brown')

class FancyPrior(object):

    def __init__(self, empirical_observations):
    
        self.gm = skmix.GaussianMixture(n_components=10)
        self.gm.fit(np.c_[empirical_observations])
        #self.kde = ss.gaussian_kde(empirical_observations)
        #breakpoint()
    def pdf(self,x):
    
        #proba = self.kde(x)
        proba = np.exp(self.gm.score_samples(np.c_[x]))

        return proba

#Set up empty obs, SLP, and initialize isochrones.
#This is needed so that we don't load_isochrones for every event (time consuming).
mags_source = { 'F087mag':20, #Fake mags needed to set proper filters
                'F146mag':20, #Fake mags needed to set proper filters
                'F213mag':20} #Fake mags needed to set proper filters

mags_lens = { 'F087mag':22, #Fake mags needed to set proper filters
              'F146mag':22, #Fake mags needed to set proper filters
              'F213mag':22} #Fake mags needed to set proper filters
obs = {'mags_source':mags_source,
       'mags_lens':mags_lens}
SLP = SourceLensProbabilities(obs, stellar_lens=True) #Initialize SLP object outside of loop (for efficiency).
SLP.load_isochrones(mass_limits=[0,10],age_limits=[9,14]) #Load isochrones outside of loop (for efficiency).
#-----------------------------------
#Begin the big loop:
#-----------------------------------
def process_rows(sub_array, start_index):
    for index in range(sub_array.shape[0]):
        #Uncomment the galactic model you want to use (SynthPop or Koshimoto):
        #PDF_distance = FancyPrior(np.genfromtxt('./koshimoto_Ds/Field'+str(int(sub_array[index,25]))+'.dat'))
        PDF_distance = FancyPrior(np.genfromtxt('./synthpop_Ds/Field'+str(int(sub_array[index,25]))+'.dat'))

        Ml = sub_array[index,10] #True value of Lens Mass
        Dl = sub_array[index,11] #True value of Lens Distance

        eventID = sub_array[index,24] #Event ID
        Field = sub_array[index,25] #Field ID

        #----Get t0_JD for target:
        #Go from 't0lens1' in arbitrary units to t0 in JD
        now = datetime.datetime.now()
        t_ref = Time(now).jd
        t0_JD = t_ref + sub_array[index,22]

        #Various Source mags:
        #1.80, 1.03, and 0.49 are AB transformed to Vega
        f087s = sub_array[index,2]-0.49
        #ef087s = sub_array[index,35]
        ef087s = np.hypot(sub_array[index,35],(0.005*f087s))

        f146s = sub_array[index,3]-1.03
        #ef146s = sub_array[index,36]
        ef146s = np.hypot(sub_array[index,36],(0.005*f146s))

        k213s = sub_array[index,4]-1.80
        #ek213s = sub_array[index,37]
        ek213s = np.hypot(sub_array[index,37],(0.005*k213s))


        #Various Lens mags:
        #1.80, 1.03, and 0.49 are AB transformed to Vega
        f087l = sub_array[index,5]-0.49
        #ef087l = sub_array[index,38]
        ef087l = np.hypot(sub_array[index,38],(0.005*f087l))

        f146l = sub_array[index,6]-1.03
        #ef146l = sub_array[index,39]
        ef146l = np.hypot(sub_array[index,39],(0.005*f146l))

        k213l = sub_array[index,7]-1.80
        #ek213l = sub_array[index,40]
        ek213l = np.hypot(sub_array[index,40],(0.005*k213l))

        rho_err = (sub_array[index,19]*np.log(10))*sub_array[index, 18]
        tE_err = (sub_array[index, 21]*np.log(10))*sub_array[index, 20]
        piEN_err = sub_array[index, 17]
        piEE_err = sub_array[index, 15]

        Source_Av = sub_array[index,8]*16 # Nishiyama+2009 A_Ks -> A_V Extinction Law

        def positive_truncnorm(mean, std, size=10000):
            if std <= 0:
                # Handle edge case: if std is 0 or negative, just return array of mean
                return np.full(size, max(mean, 1e-10))
            a, b = (0 - mean) / std, np.inf
            return truncnorm.rvs(a, b, loc=mean, scale=std, size=size)
        #-------------------
        #Set up observables:
        #-------------------

        mags_source = {'F087mag':np.random.normal(f087s,ef087s,10000),
                   'F146mag':np.random.normal(f146s,ef146s,10000),
                   'F213mag':np.random.normal(k213s,ek213s,10000)}

        mags_lens = {'F087mag':np.random.normal(f087l,ef087l,10000),
                   'F146mag':np.random.normal(f146l,ef146l,10000),
                   'F213mag':np.random.normal(k213l,ek213l,10000)}

        if rho_err > sub_array[index,18]: #If rho_error is larger than rho, then don't use rho as an observable.
            obs = {'log10(t_E)': np.log10(positive_truncnorm(sub_array[index, 20], tE_err)),
            #'log10(rho_s)':np.log10(np.random.normal(sub_array[index,18],sub_array[index,19],10000)),
            'pi_EN': np.random.normal(sub_array[index, 16], piEN_err, 10000),
            'pi_EE': np.random.normal(sub_array[index, 14], piEE_err, 10000),
            'mags_source': mags_source,
            'mags_lens': mags_lens,
            'log10(mu_rel_hel)': np.log10(positive_truncnorm(sub_array[index, 28], sub_array[index, 30])),
            'log10(Av_s)': np.log10(positive_truncnorm(Source_Av, 0.1))}
        else:
            obs = {'log10(t_E)': np.log10(positive_truncnorm(sub_array[index, 20], tE_err)),
            'log10(rho_s)':np.log10(positive_truncnorm(sub_array[index,18], rho_err)),
            'pi_EN': np.random.normal(sub_array[index, 16], piEN_err, 10000),
            'pi_EE': np.random.normal(sub_array[index, 14], piEE_err, 10000),
            'mags_source': mags_source,
            'mags_lens': mags_lens,
            'log10(mu_rel_hel)': np.log10(positive_truncnorm(sub_array[index, 28], sub_array[index, 30])),
            'log10(Av_s)': np.log10(positive_truncnorm(Source_Av, 0.1))}

        #--------------------------
        #Run DE:
        #--------------------------
        SLP.modify_observables(observables=obs,t0=t0_JD,ra=sub_array[index,0],dec=sub_array[index,1]) #stellar_lens=False
        logging.info('Field '+str(int(sub_array[index,25]))+'.dat')
        logging.info('Event '+str(int(sub_array[index,24])))
        SLP.generate_GM()
        SLP.bounds[1] = [6,15] #kpc, hard boundary on source distance.

        SLP.priors[1] = PDF_distance #Prior from PopSynth or Koshimoto distribution set up earlier.
        SLP.bounds[7] = [0,15] # Hard boundaries on source Av extinction.

        #SLP.update_priors() #Be careful with this, it resets previously established priors to uniform or other defaults.

        res = SLP.de(popsize=9) ### Initial guess
        #breakpoint()
        de_obs = SLP.generate_observables(res['x'])

        #----------------------------
        #Check is model is plausible:
        #----------------------------
        logging.info("Event "+str(int(sub_array[index,24]))+" Model is ", SLP.model_is_plausible(res['x']))

        #--------------
        #Generate MCMC:
        #--------------
        seed = res['x']   
        samp = SLP.mcmc([seed],n_chains=20000)
        mcmc = samp.get_chain()

        #----------------------------
        #Generate pyLIMASS mcmc chain:
        #----------------------------
        chain = samp.get_chain()
        likely = samp.get_log_prob()
        
        directory_path_np = "./outputs/stars_seed"+GULLS_seed
        if not os.path.exists(directory_path_np):
            os.makedirs(directory_path_np)
        
        np.savez_compressed(directory_path_np+"/Field_"+str(int(Field))+"_Event_"+str(int(eventID)), chain=chain, truth=sub_array[index], likelihood=likely, DE_obs=de_obs, input_obs=obs)

        logging.info("Stellar_lens = ", SLP.stellar_lens)
        logging.info("Ml,Dl = ", Ml,Dl)

# Do the multiprocessing below here:

def main():
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(processName)s: %(message)s")

    # Split the main data array into chunks for each process
    num_processes = 1
    chunks = np.array_split(data, num_processes)

    # Compute proper global start indices for each chunk
    offsets = np.cumsum([0] + [chunk.shape[0] for chunk in chunks[:-1]])

    # DEBUG MODE: Disable multiprocessing
    #for i, (chunk, offset) in enumerate(zip(chunks, offsets)):
    #    logging.info(f"[DEBUG] Running serially: chunk {i+1} offset {offset}, rows {chunk.shape[0]}")
    #    process_rows(chunk, offset)  # Call directly — allows pdb.set_trace()

    # Launch each process
    processes = []
    for i, (chunk, offset) in enumerate(zip(chunks, offsets)):
        logging.info(f"Launching process {i+1} with offset {offset} and {chunk.shape[0]} rows")
        p = multiprocessing.Process(target=process_rows, args=(chunk, offset))
        p.start()
        processes.append(p)

    # Join all processes
    for p in processes:
        p.join()

if __name__ == "__main__":
    main()