import numpy as np

def RomanDetectorProperties(band='F146'):
    '''
    inputs (units):
            bands: band name
    -------------------------------------------------------------------------------------------------------------------------------------------
    output (units):
            sigma_fl       (#): uncertainty in fl using the analytic estimate by calculating the mean and the variance of the superposed PSFs 
                                of the lens and source separated by Delta_x angular distance after time T of the peak of the microlensing LC
    -------------------------------------------------------------------------------------------------------------------------------------------
    Other input information/RomanFacts (units):
            FWHM       (arcsec): FWHM of the PSF for a given filter [Source: https://roman.gsfc.nasa.gov/science/WFI_technical.html]
            n_eff_corner    (#): effective number of pixels covered by a PSF of single source at the corner of the detector [Source: https://roman.gsfc.nasa.gov/science/WFI_technical.html]
            n_eff_center    (#): effective number of pixels covered by a PSF of single source at the center of the detector [Source: https://roman.gsfc.nasa.gov/science/WFI_technical.html]
            ZEROMAG       (mag): Mag giving ZEROFLUX photons/s detected [Source: detector file sent by Farzaneh]
            ZEROFLUX   (sec^-1): Photons per second from a reference source [Source: detector file sent by Farzaneh]
            PIXELSCALE (arcsec): pixel size [Source: Mathew and detector file sent by Farzaneh]
            PixArea  (arcsec^2): PixArea = PIXELSCALE^2 and it is the solid angle in the sky from where single pixel can detect photons
            mBG     (arcsec^-2): apparent magnitude of the random background sources adding photons per arcsec^2 solid angle in the sky [Source: Matthew]
                                -----------------------------------------------------------------------------------------
                                Band name  FWHM	    n_eff_corner	n_eff_center   ZEROMAG	ZEROFLUX	PIXELSCALE	mBG  
                                -----------------------------------------------------------------------------------------
                                'F062':	   0.058,	7.35,	        3.8,	       26.6014,	1,	        0.11,	    21.5
                                'F087':	   0.073,	9.35,	        4.04,	       26.2832,	1,	        0.11,	    21.5
                                'F106':	   0.087,	10.96,	        4.83,	       26.3301,	1,	        0.11,	    21.5
                                'F129':	   0.106,	11.79,	        6.63,	       26.3288,	1,	        0.11,	    21.5
                                'F158':	   0.128,	12.63,	        9.65,	       26.3535,	1,	        0.11,	    21.5
                                'F184':	   0.146,	17.15,	        15.52,	       25.8904,	1,	        0.11,	    21.5
                                'F213':	   0.169,	20.38,	        20.14,	       25.8411,	1,	        0.11,	    21.5
                                'F146':	   0.105,	12.18,	        7.37,	       27.5619,	1,	        0.11,	    21.5
            Note- Area and solid angle are used interchangeably
    '''
    RomanBands = ['F062', 'F087', 'F106', 'F129', 'F158', 'F184', 'F213', 'F146']
    if band in RomanBands:
        pass
    else:
        print("The %s band is not included in Roman detector. The available bands are: 'F062', 'F087', 'F106', 'F129', 'F158', 'F184', 'F213', 'F146' "%band)
        return np.nan
    
    FWHM_id,	    n_eff_corner_id,	n_eff_center_id,   ZEROMAG_id,	ZEROFLUX_id,	PIXELSCALE_id,	mBG_id = 0, 1, 2, 3, 4, 5, 6  

    RomanDetector = {'F062': np.array([   0.058,	7.35,	        3.8,	       26.6014,	1,	        0.11,	    21.5]),
                     'F087': np.array([	  0.073,	9.35,	        4.04,	       26.2832,	1,	        0.11,	    21.5]),
                     'F106': np.array([   0.087,	10.96,	        4.83,	       26.3301,	1,	        0.11,	    21.5]),
                     'F129': np.array([   0.106,	11.79,	        6.63,	       26.3288,	1,	        0.11,	    21.5]),
                     'F158': np.array([   0.128,	12.63,	        9.65,	       26.3535,	1,	        0.11,	    21.5]),
                     'F184': np.array([   0.146,	17.15,	        15.52,	       25.8904,	1,	        0.11,	    21.5]),
                     'F213': np.array([   0.169,	20.38,	        20.14,	       25.8411,	1,	        0.11,	    21.5]),
                     'F146': np.array([   0.105,	12.18,	        7.37,	       27.5619,	1,	        0.11,	    21.5])
                    }
    return {'FWHM': RomanDetector[band][FWHM_id]*1000               # 1000 factor is to convert arcsec to mas    
            , 'n_eff_corner': RomanDetector[band][n_eff_corner_id] 
            , 'n_eff_center': RomanDetector[band][n_eff_center_id]
            , 'ZEROMAG': RomanDetector[band][ZEROMAG_id]            # mag
            , 'ZEROFLUX': RomanDetector[band][ZEROFLUX_id]          # sec^-1	
            , 'PIXELSCALE': RomanDetector[band][PIXELSCALE_id]      # arcsec^2
            , 'mBG': RomanDetector[band][mBG_id]                     # arcsec^-2
              }

    #s0          = FWHM / ( 2*np.sqrt(2*np.log(2)) )   # we assume Gaussian PSF such that the spread of the Gaussian s0 = FWHM/(2*np.sqrt(2*np.log(2)))

def FWHM(band='F146', psf_type='corner'):#~~~~~~~This function has changed to psf_type independent~~~~~~~~
    detector = RomanDetectorProperties(band=band)
    if psf_type == 'corner':
        FWHM = detector['FWHM']*0.001/detector['PIXELSCALE']#*0.001 factor to conver mas to arcsec
    elif psf_type == 'center':
        FWHM = detector['FWHM']*0.001/detector['PIXELSCALE']#For now we assume same for corner and center
    return FWHM
def fwhm_to_sigma(FWHM):
    """
    Convert Full Width at Half Maximum (FWHM) to standard deviation (sigma) for a Gaussian.

    Parameters:
        FWHM (float or np.ndarray): Full Width at Half Maximum

    Returns:
        sigma (float or np.ndarray): Standard deviation
    """
    return FWHM / (2 * np.sqrt(2 * np.log(2)))

def fNm(mG, texp, cadence, stack_duration = 72, ZEROFLUX = 1, ZEROMAG = 27.5):
    '''
    inputs (units):
            m                (mag): apparent magnitude of a point source in band m
            texp             (sec): exposure time
            cadence          (min): time separation between the two images
            stack_duration (days) : duration over which images are stacked
            ZEROMAG          (mag): Mag giving ZEROFLUX photons/s detected
            ZEROFLUX      (sec^-1): Photons per second from a reference source
    output (units):
            Nm      (# per season): total number of photons in a given band m per season (for a specific exposure time and cadence)
    '''
    Nexp = stack_duration*24*60/cadence # Nexp images at different epochs during the stack_duration
    return ZEROFLUX * texp * Nexp * ( 10**(-0.4*(mG - ZEROMAG)) ) # check if we need to multiply this with FWHM or s0 -> no ZEROFLUX is normalized such that it is photons/s

def Num_of_photons(mG, band='F146', SetParamsManually = (None, None, None)): #SetParamsManually = (texp, cadence, stack_duration)
    RomanBands = ['F062', 'F087', 'F106', 'F129', 'F158', 'F184', 'F213', 'F146']
    if band in RomanBands:
        pass
    else:
        print("The %s band is not included in Roman detector. The available bands are: 'F062', 'F087', 'F106', 'F129', 'F158', 'F184', 'F213', 'F146' "%band)
        return np.nan
    
    if SetParamsManually == (None, None, None):
        if band=='F146':
            texp, cadence, stack_duration = 60, 15, 9
        else: 
            texp, cadence, stack_duration = 60, 6*60, 72
    else:
        texp, cadence, stack_duration = SetParamsManually
    detector = RomanDetectorProperties(band=band)
    return fNm(mG, texp, cadence, stack_duration = stack_duration, ZEROFLUX = detector['ZEROFLUX'], ZEROMAG = detector['ZEROMAG'])


def fNs_Nl_Nbg(Source_mag, Lens_mag, band='F087', texp=40, cadence=15, stack_duration = 72):
    detector = RomanDetectorProperties(band=band)

    ZEROMAG    = detector['ZEROMAG']      # mag
    ZEROFLUX   = detector['ZEROFLUX']     # sec^-1
    mBG        = detector['mBG']          # arcsec^-2
    PixArea    = detector['PIXELSCALE']**2   # arcsec^2
    neff_pixel = detector['n_eff_corner'] # # we choose to use n_eff corner for conservative estimate of the error in fl

    Ns          = fNm(Source_mag, texp, cadence, stack_duration = stack_duration, ZEROFLUX = ZEROFLUX, ZEROMAG = ZEROMAG) #number of photons coming from the source
    Nl          = fNm(Lens_mag, texp, cadence, stack_duration = stack_duration, ZEROFLUX = ZEROFLUX, ZEROMAG = ZEROMAG)   #number of photons coming from the lens
    Nbackground = neff_pixel*PixArea*fNm(mBG, texp, cadence, stack_duration = stack_duration, ZEROFLUX = ZEROFLUX, ZEROMAG = ZEROMAG)    #number of photons due to background
    
    return Ns, Nl, Nbackground

def BAG07(Ntot=1e8, s0=100, Delta_x=50, fl=0.5):
    sigma_fl      = np.sqrt(2/Ntot) * ( (s0/Delta_x)**2) * ( 1/np.abs(1- 2*fl) )
    sigma_Delta_x = Delta_x*(1/np.sqrt(2*Ntot))*(s0**2)/(fl*(1-fl)*(Delta_x**2))
    return [sigma_fl, sigma_Delta_x]

def CDCS(Ntot1=1e8, Ntot2=1e8, s0=100, Delta_x=50, fl1=0.5 , fl2=0.2):
    sigma_fl      = np.sqrt(2/Ntot1) * ( (s0/Delta_x)**2) * ( 1/np.abs(1- 2*fl1) )
    sigma_Delta_x = Delta_x*np.sqrt(2/Ntot1)*(s0**2)*np.abs(1-2*fl2)/(np.abs(fl1-fl2)*(Delta_x**2))
    return [sigma_fl, sigma_Delta_x]


def sigma_eff(sigma=100, fbg=0.0, L=1000):
    out = np.sqrt( (sigma**2)*(1-fbg) + fbg*(L**2)/12)
    return out




def elongation_beta_phi(N=1e8, sigma=100, beta=50, phi=0, fl=0.5, fbg=0.0, L=1000):
    sigma = sigma_eff(sigma=sigma, fbg=fbg, L=L)

    cov00 = ( (sigma**4) / (beta**2 )) * ( 1/( (fl*(1-fl))**2 ) ) * (1/N) 
    cov01 = ( (sigma**2) / (beta )   ) * ( 1/( (fl*(1-fl)) ) ) * (1/(2*N)) * np.sin(4*phi) 
    cov10 = cov01
    cov11 = ( (sigma**4) / (beta**4 )) * ( 1/( (fl*(1-fl))**2 ) ) * (1/(2*N)) * (np.cos(4*phi) + 3)
    return np.array([[cov00,cov01],
                     [cov10,cov11]])

def elongation_fl_phi(N=1e8, sigma=100, beta=50, phi=0, fl=0.5, fbg=0.0, L=1000):
    sigma = sigma_eff(sigma=sigma, fbg=fbg, L=L)

    cov00 = ( (sigma**4) / (beta**4 )) * ( 1/( (1-2*fl)**2 ) ) * (4/N) 
    cov01 = -( (sigma**2) / (beta**2 )   ) * ( 1/( (np.abs(1-2*fl)) ) ) * (1/(N)) * np.sin(4*phi) 
    cov10 = cov01
    cov11 = ( (sigma**4) / (beta**4 )) * ( 1/( (fl*(1-fl))**2 ) ) * (1/(2*N)) * (np.cos(4*phi) + 3)
    return np.array([[cov00,cov01],
                     [cov10,cov11]])


def cdcs_beta_phi(Nw=1e8,Nz=1e8, sigmaw=100, sigmaz=100, beta=50, phi=0, fw=0.1, fz=0.5, fbgw=0.2,fbgz=0.1, L=1000):
    sigmaw = sigma_eff(sigma=sigmaw, fbg=fbgw, L=L)
    sigmaz = sigma_eff(sigma=sigmaz, fbg=fbgz, L=L)

    cov00 = ( (sigmaz**2) / Nz + (sigmaw**2) / Nw) * ( 1/( (fw-fz)**2 ) ) * (1/(beta**2))*(beta**2)
    cov01 = -( fz*(1-fz) / Nz + fw*(1-fw) / Nw) * ( beta/( (fw-fz)**2 ) ) * (np.sin(4*phi)/4)
    cov10 = cov01
    cov11 = ( (sigmaz**2) / Nz + (sigmaw**2) / Nw) * (1/(beta**2)) * ( 1/( (fw-fz)**2 ) ) 
    return np.array([[cov00,cov01],
                     [cov10,cov11]])


def elong_sigma_beta2_flerr_bkg(sigma, beta, f_l, N, sigma_fl):
    term1 = sigma**4 / (beta**2 * (f_l - 1)**2 * f_l**2 * N)
    term2 = sigma**2 / (N * f_l * (1 - f_l))
    term3 = (beta**2 * (1 - 2*f_l)**2 * sigma_fl**2) / (4 * (f_l - 1)**2 * f_l**2)
    term4 = beta**2 / (2 * N)
    return term1 + term2 + term3 + term4

def cdcs_sigma_beta2_flerr_bkg(f_w, f_z, sigma_z, sigma_w, sigma_fw, sigma_fz, N_w, N_z, beta):
    denominator = (f_w - f_z) ** 2
    
    term1 = sigma_z**2 / N_z
    term2 = sigma_w**2 / N_w
    term3 = beta**2 * (sigma_fw**2 + sigma_fz**2)
    term4 = beta**2 * ((f_w * (1 - f_w)) / N_w + (f_z * (1 - f_z)) / N_z)
    
    return (term1 + term2 + term3 + term4) / denominator


