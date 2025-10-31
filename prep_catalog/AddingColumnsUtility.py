from itertools import combinations
import numpy as np
import pandas as pd
import os
import RomanLib as Roman


weather_file= "WFIRST6-72.weather"


Groups = {'/overguide_6hcc_wrf':0, 
          '/overguide_6hcc_wrk':1,
          '/overguide_6hcc_wzf':2,
          '/overguide_6hcc_wzk':3,
          '/overguide_6hcc_wyf':4,
          '/overguide_6hcc_wyk':5
          }

obs_num2str = {0: 'W146',
               1: 'R062',
               2: 'Z087',
               3: 'F184',
               4: 'K213',
               5: 'Y106'}

obs_str2num = {'W146': 0,
               'R062': 1,
               'Z087': 2,
               'F184': 3,
               'K213': 4,
               'Y106': 5}

obs_dict = {'/overguide_6hcc_wrf': [obs_str2num['W146'], obs_str2num['R062'], obs_str2num['F184']],
            '/overguide_6hcc_wrk': [obs_str2num['W146'], obs_str2num['R062'], obs_str2num['K213']],
            '/overguide_6hcc_wyf': [obs_str2num['W146'], obs_str2num['Y106'], obs_str2num['F184']],
            '/overguide_6hcc_wyk': [obs_str2num['W146'], obs_str2num['Y106'], obs_str2num['K213']],
            '/overguide_6hcc_wzf': [obs_str2num['W146'], obs_str2num['Z087'], obs_str2num['F184']],
            '/overguide_6hcc_wzk': [obs_str2num['W146'], obs_str2num['Z087'], obs_str2num['K213']]}

band_dict = {'W146': 'F146',
             'R062': 'F062',
             'Z087': 'F087',
             'F184': 'F184',
             'K213': 'F213',
             'Y106': 'F106'}
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



#~~~~~~~~~~~~~~~~~~Lens mag error calculations~~~~~~~~~~~~~~~~~~~~~~
def fl_from_fs_ms_ml(fs, ms, ml):
    """
    Compute f_l from f_s, m_s, m_l:
    f_l = f_s * 10^((m_s - m_l)/2.5)
    """
    return fs * 10 ** ((ms - ml) / 2.5)

def delta_ms(ms, fs, delta_Fbase, delta_fs):
    """
    Compute delta m_s:
    delta m_s = (2.5 / ln 10) * sqrt( delta_fbase^2 + (delta_fs / fs)^2 )
    """
    F0 = 1#(10**(-ms/2.5))/fs
    delta_fbase =(delta_Fbase/F0)
    return (2.5 / np.log(10)) * np.sqrt(delta_fbase**2 + (delta_fs / fs)**2)

def delta_ml(ms, fs, fl, delta_Fbase, delta_fs, delta_fb=0):
    """
    Compute delta m_l:
    delta m_l = (2.5 / ln 10) * sqrt(
        delta_fbase^2 +
        ( sqrt( delta_fbase^2 + delta_fs^2 + delta_fb^2 ) / fl )^2
    )
    """
    F0 = 1#(10**(-ms/2.5))/fs
    delta_fbase = (delta_Fbase/F0)
    return (2.5 / np.log(10)) * np.sqrt(
        delta_fbase**2 +
        (np.sqrt(delta_fbase**2 + delta_fs**2 + delta_fb**2) / fl) ** 2
    )
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#~~~~~~~~~~~~~~~~~~Microlensing tE error calculations Analytically~~~~~~~~~~~~~~~~~~~~~~
def ftE_err_wrong_tsubstitution(u0, t0, tE, sigma_p):
    invtE_err2 = ((2.5 / np.log(10))*np.pi*t0**2*(1/u0 + 3*u0 + 4/np.sqrt(2 + u0**2) + 1/np.sqrt(4 + u0**2) - 3*np.sqrt(4 + u0**2)))/(2.*tE**4*sigma_p**2)
    return 1/np.sqrt(np.abs(invtE_err2))


def ftE_err_corrected(u0, t0, tE, sigma_p):
    cons = 2.5 / np.log(10)
    sqrt_4_u0sq = np.sqrt(4 + u0**2)
    sqrt_term = np.sqrt(8 + 6 * u0**2 + u0**4)

    numerator = 3 * cons**2 * np.pi * (
        4 * (-3 + sqrt_term) +
        u0 * (sqrt_4_u0sq - u0 * (7 + u0**2 - u0 * sqrt_4_u0sq))
    )
    
    denominator = 2 * tE**2 * sqrt_4_u0sq * sigma_p**2
    invtE_err2 = np.abs(numerator / denominator)
    return 1/np.sqrt(invtE_err2)

def microlensing_curvature_term(u0, t0, tE, sigma_p):
    sqrt2_term = np.sqrt(2 + u0**2)
    sqrt4_term = np.sqrt(4 + u0**2)

    numerator = (
        -5.55507 * u0
        - 5.55507 * u0**3
        - 22.2203 * sqrt2_term
        + 16.6652 * sqrt4_term
        + 5.55507 * u0**2 * sqrt4_term
    )
    
    denominator = tE**2 * sigma_p**2

    invtE_err2 = np.abs(numerator / denominator)
    return 1/np.sqrt(invtE_err2)


ftE_err = ftE_err_corrected
#ftE_err = ftE_err_wrong_tsubstitution
#ftE_err = microlensing_curvature_term
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def texp_cadence_color_cadence(GrpNum):
    return (66.88, 12.142, 6*60)

def load_weather_sequence(file_path):
    weather_sequence = {}
    
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()  # Remove any leading/trailing whitespace
            if not line:
                continue  # Skip empty lines
            try:
                time, condition = line.split()
                weather_sequence[float(time)] = int(condition)
            except ValueError:
                print(f"Skipping invalid line in file: {line}")
    
    return weather_sequence

def in_season(t0, Paramfile, weather_sequence):
    if int(t0) < 0 or int(t0) > Paramfile['NUM_SIM_DAYS']:
        return 0
    time_key = round(t0 * 4) / 4
    return 1 if weather_sequence.get(time_key, 0) > 0 else 0

vin_season = np.vectorize(in_season)

weather_sequence = load_weather_sequence(weather_file)

Paramfile = {
    'NUM_SIM_DAYS': 2010,
    'num_observatories': 15}

def compute_errors(df, GrpNum, ObsNum, stack_duration, texp, cadence, background=False, cutout=5):#nothing to do with Fisher errors
    named_band = obs_num2str[ObsNum]

    Source_mag               = df[f'Source_{named_band}']
    Lens_mag                 = df[f'Lens_{named_band}']
    Ns, Nl, Nbg              = Roman.fNs_Nl_Nbg(Source_mag, Lens_mag, band=band_dict[named_band], texp=texp, cadence=cadence, stack_duration=stack_duration)
    df[f'Ns_{named_band}']   = Ns
    df[f'Nl_{named_band}']   = Nl
    df[f'Nbg_{named_band}']  = Nbg
    Ntot                     = Ns + Nl

    fs                       = df[f'Obs_{ObsNum}_fs']
    df[f'Obs_{ObsNum}_fl']   = fl_from_fs_ms_ml(fs, Source_mag, Lens_mag)

    detector = Roman.RomanDetectorProperties(band=band_dict[named_band])
    sigma    = Roman.fwhm_to_sigma(detector['FWHM'])
    fl       = df[f'Obs_{ObsNum}_fl']

    # Error columns
    fs_err    = df[f'ObsGroup_{GrpNum}_fs{ObsNum}_err']
    Fbase_err = df[f'ObsGroup_{GrpNum}_Fbase{ObsNum}_err']#check is this is fbase error or Fbase error?

    df[f'Obs_{named_band}_eml']       = delta_ml(Source_mag, fs, fl, Fbase_err, fs_err)
    df[f'Obs_{named_band}_ems']       = delta_ms(Source_mag, fs, Fbase_err, fs_err)
    df[f'Obs_{named_band}_fblendbkg'] = 1 - fs - fl
    df[f'Obs_{named_band}_mblendbkg'] = Source_mag + 2.5 * np.log10(fs) - np.log10(1 - fs - fl)
    df['tE_err_hv']                   = ftE_err(df['u0lens1'], df['t0lens1'], df['tE_helio'], df[f'Obs_{named_band}_ems'])


    beta     = df['beta_helio']
    if background:
        fbg = 1 - fs - fl
        cov = Roman.elongation_beta_phi(N=Ntot, sigma=sigma, beta=beta, phi=0, fl=fl, fbg=fbg, L=cutout*sigma)
    else:
        fbg = 0.0
        cov = Roman.elongation_beta_phi(N=Ntot, sigma=sigma, beta=beta, phi=0, fl=fl, fbg=fbg, L=cutout*sigma)
    df[f'elong_ebeta_helio_{named_band}']  = np.sqrt(cov[0,0]/2)
    df[f'elong_ePA_helio_{named_band}']    = np.sqrt(cov[1,1]/2)
    df[f'elong_emurel_helio_{named_band}'] = df['murel_helio'] * df[f'elong_ebeta_helio_{named_band}'] / beta
    return df

def prepare_for_LensFluxAnalysis(df, Paramfile=Paramfile, weather_sequence=weather_sequence, Tmax=2010, background=False, cutout=5, key='/overguide_6hcc_wzk'):
    """
    Add lens flux analysis columns to DataFrame for each band.
    """
    obs    = obs_dict[key]
    GrpNum = Groups[key]
    named_bands = [obs_num2str[num] for num in obs]

    df['in_season']      = vin_season(np.array(df['t0lens1']), Paramfile, weather_sequence)
    df['beta_helio']     = np.maximum(Tmax - df['t0lens1'], df['t0lens1']) * df['murel_helio'] / 365.25 #used for elongation baseline
    df['beta_helio_max'] = Tmax * df['murel_helio'] / 365.25 #used for CDCS baseline as it is signed shift
    #(Tmax - df['t0lens1']) * df['murel_helio'] / 365.25

    texp, cadence, color_cadence = texp_cadence_color_cadence(GrpNum)

    for named_band in named_bands:
        ObsNum = obs_str2num[named_band]
        if named_band=='W146':
            params = {'stack_duration': 9, 'texp': texp, 'cadence': cadence}
        else:
            params = {'stack_duration': 72, 'texp': texp, 'cadence': color_cadence}
        df = compute_errors(df, GrpNum, ObsNum, params['stack_duration'], params['texp'], params['cadence'], background=background, cutout=cutout)
    return df

def add_cdcs_error_columns(df, key='/overguide_6hcc_wzk'):
    beta = df['beta_helio_max']#used for CDCS baseline as it is signed shift
    obs    = obs_dict[key]
    named_bands = [obs_num2str[num] for num in obs]

    for band1, band2 in combinations(named_bands, 2):
        col1 = f'Obs_{obs_str2num[band1]}_fl'
        col2 = f'Obs_{obs_str2num[band2]}_fl'
        fl1, fl2 = df[col1], df[col2]

        Ns = df['Ns_%s'%band1]
        Nl = df['Nl_%s'%band1]
        Ntot1 = Ns+Nl
        Ns = df['Ns_%s'%band2]
        Nl = df['Nl_%s'%band2]
        Ntot2 = Ns+Nl
        detector = Roman.RomanDetectorProperties(band=band_dict[band1])
        sigma1   = Roman.fwhm_to_sigma(detector['FWHM'])#mas
        detector = Roman.RomanDetectorProperties(band=band_dict[band2])
        sigma2   = Roman.fwhm_to_sigma(detector['FWHM'])#mas

        cov = Roman.cdcs_beta_phi(Nw=Ntot1,Nz=Ntot2, sigmaw=sigma1, sigmaz=sigma2, beta=beta, phi=0, fw=fl1, fz=fl2, fbgw=0.0,fbgz=0.0, L=1000)
        df[f'cdcs_ebeta_helio_{band1}{band2}'] = np.sqrt(cov[0,0])
        df[f'cdcs_emurel_helio_{band1}{band2}'] = df['murel_helio']*df[f'cdcs_ebeta_helio_{band1}{band2}']/beta
        df[f'cdcs_ePA_helio_{band1}{band2}'] = np.sqrt(cov[1,1])
    return df


def process_hdf5_with_lens_flux_analysis(input_h5_path, output_h5_path, Tmax=2010, overwrite=True, background=False, cutout=5):
    if not os.path.exists(input_h5_path):
        raise FileNotFoundError(f"Input file not found: {input_h5_path}")
    
    with pd.HDFStore(input_h5_path, mode='r') as store:
        available_keys = list(store.keys())
        print(f"Available keys in {os.path.basename(input_h5_path)}: {available_keys}")
    
    results = {}
    
    write_mode = 'w' if overwrite else 'a'
    
    with pd.HDFStore(output_h5_path, mode=write_mode) as new_store:
        
        for key in available_keys:
            print(f"\nProcessing key: {key}")
            
            if key not in Groups:
                print(f"Warning: Key {key} not found in Groups dictionary. Skipping...")
                results[key] = {"status": "skipped", "reason": "key not in Groups dictionary"}
                continue
                
            try:
                with pd.HDFStore(input_h5_path, mode='r') as store:
                    if key in store:
                        df = store[key]
                        original_shape = df.shape
                        print(f"Original DataFrame shape for {key}: {original_shape}")
                        pd.options.display.max_columns = None
                        display(df.head())  
                    else:
                        print(f"Key {key} not found in the HDF5 file. Skipping...")
                        results[key] = {"status": "skipped", "reason": "key not found in file"}
                        continue
                
                df = prepare_for_LensFluxAnalysis(df, Tmax=Tmax, key=key, background=background, cutout=cutout)
                df = add_cdcs_error_columns(df, key=key)
                
                new_store.put(key, df, format='table', data_columns=True)
                
                new_shape = df.shape
                print(f"Processed and saved {key} - New DataFrame shape: {new_shape}")
                
                mask = (df['in_season'] == 1) & (df['u0lens1'] < 3.0) & (df['u0lens1'] > -3.0)
                in_season_count = np.sum(mask)
                print(f"In-season events with |u0| < 3: {in_season_count}")
                
                results[key] = {
                    "status": "success",
                    "original_shape": original_shape,
                    "final_shape": new_shape,
                    "in_season_count": in_season_count,
                    "in_season_RomanEvents": df[mask]['final_weight'].sum(),
                    "total_events": len(df)
                }
                
            except Exception as e:
                print(f"Error processing key {key}: {str(e)}")
                results[key] = {"status": "error", "error_message": str(e)}
                continue
    
    print(f"\nAll processing complete! Results saved to: {output_h5_path}")
    
    with pd.HDFStore(output_h5_path, mode='r') as store:
        new_keys = list(store.keys())
        print(f"Keys in new file: {new_keys}")
        for key in new_keys:
            df_shape = store[key].shape
            print(f"  {key}: shape {df_shape}")
    
    return results

def process_multiple_files(file_configs, Tmax=2010):
    all_results = {}
    
    for config in file_configs:
        input_path = config['input']
        output_path = config['output']
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(input_path)}")
        print(f"Output: {os.path.basename(output_path)}")
        print(f"{'='*60}")
        
        try:
            results = process_hdf5_with_lens_flux_analysis(
                input_path, output_path, Tmax=Tmax
            )
            all_results[os.path.basename(input_path)] = results
        except Exception as e:
            print(f"Failed to process {input_path}: {str(e)}")
            all_results[os.path.basename(input_path)] = {"status": "failed", "error": str(e)}
    
    return all_results
