from pathlib import Path

import numpy as np
import pagn

from datetime import datetime, timedelta
import pagn.constants as ct
from scipy.interpolate import interp1d
from scipy.stats import rv_histogram
import NT_disk_Eqns_V2 as jscript
import binary_formation_distribution_V12 as myscript
import imf 
import powerlaw

def parse(value):
    try:
        if not '_' in value:
            return int(value)
        raise ValueError
    except ValueError:
        try:
            if not '_' in value:
                return float(value)
            raise ValueError
        except ValueError:
            try:
                if ':' in value:
                    parts = value.split(':')
                    if len(parts) == 3:
                        hours = int(parts[0])
                        minutes = int(parts[1])
                        seconds, microseconds = map(float, parts[2].split('.')) if '.' in parts[2] else (int(parts[2]), 0)
                        return timedelta(hours=hours, minutes=minutes, seconds=seconds, microseconds=int(microseconds))
                return datetime.strptime(value, "%y%m%d_%H%M")
            except ValueError:
                return value

def load_file(filename):
    params = {}
    data = {}
    
    with open(filename, 'r') as file:
        for line in file:
            if line=="Parameters:\n": continue
            elif line=="\n": continue
            elif line=="Data:\n": break
            else:
                line_splitted = line.strip().split()
                if len(line_splitted)==3: 
                    params[line_splitted[0]] = parse(line_splitted[2])
                else: 
                    params[line_splitted[0]] = []
                    for i in range(2, len(line_splitted)): 
                        params[line_splitted[0]].append(parse(line_splitted[i]))

        headers = file.readline().strip().split(sep=', ')
        data = {header: [] for header in headers}

        for line in file:
            values = line.strip().split()
            for i, header in enumerate(headers):
                data[header].append(parse(values[i]))
        
        for header in headers: data[header] = np.array(data[header])
    return params, data

def timescale_VRR(MSMBH, m, N, r):
    omega=(ct.G * MSMBH / (r**3))**(1/2)
    t_vrr= (2*np.pi/omega) * (MSMBH /(m*np.sqrt(N)))
    return t_vrr

def compute_torque_function(disk, M, Mbh, TT, wind):
    Gamma_tot = myscript.compute_torque(disk, M, Mbh, TT, wind)
    return interp1d(disk.R, Gamma_tot, kind='linear', fill_value='extrapolate')

def mass_draw(BIMF):
    if BIMF=='Tagawa':
            #Tagawa et al 2020 BIMF
                mass = imf.make_cluster(100, massfunc='salpeter', alpha=2.3, mmin=20, mmax=140)[0]
                if 20<=mass<40:
                    mass_bh=mass/4
                elif 40<=mass<=55:
                    mass_bh=10
                elif 55<=mass<=120:
                    mass_bh=mass/13 + 5.77
                else:
                    mass_bh=15
    
    elif BIMF=='Vaccaro':
    #Actually from Iorio et al 2023, but file provided by MP Vaccaro
        mass_sec=np.genfromtxt("BHs_single_Zsun_rapid_nospin.dat",usecols=(0),skip_header=3,unpack=True)
        n = np.random.randint(0, len(mass_sec))
        mass_bh=mass_sec[n]

    elif BIMF=='PY':
        mass_bh=10

    return mass_bh

def f_cap(M, m, R, t_disc, N, disk):

    t_vrr=timescale_VRR(M, m, N, R)

    f=interp1d(disk.R, disk.h, kind='linear', fill_value='extrapolate')
    h=f(R)
    f_cap=0
    n=100
    cos_is=np.linspace(0, 1, n)
    for cos_i in cos_is:
        t_align = jscript.T_align(disk, M, m, cos_i, h, R)
        if t_align<t_vrr and t_align<(t_disc*365*24*60*60):
            f_cap+=1
    return  f_cap/n

def radial_pdf(M, R, Rmax, n, RD):
    R_g=M*ct.MSun * ct.G /(ct.c*ct.c)
    T_clust = 10**6 * ct.yr
    if RD=='Bartko':
            gamma=-2.5
            R_min = jscript.R_in(M, 10 * ct.MSun, T_clust)
            a=powerlaw.Power_Law(alpha=gamma+2, xmin=R_min, xmax=Rmax)
            pdf=a._pdf_base_function(R)
    if RD=='PY':
        gamma=-1.8
        R_min = 6*R_g
        a=powerlaw.Power_Law(alpha=gamma+2, xmin=R_min, xmax=Rmax)
        pdf=a._pdf_base_function(R)
        
    elif RD=='Rom':
        mbh=10*ct.MSun
        mstar=1*ct.MSun
        a=jscript.RomDistribution(MBH=M, mbh=mbh, mstar=mstar, N=n)
        pdf=a._pdf(R)
    return pdf

def gw_v(M, m, R):
    v = - 64/5 * (ct.G**3)/(ct.c**5) * (M*m*(M+m))/(R**3)
    return v

def mig_v(M, m, R):
    R_g=M * ct.G /(ct.c*ct.c)
    vstar=-1.3e-6 * (m/(10*ct.MSun))/(M/(1e5*ct.MSun)) * (R/10*R_g)**(-3)
    return vstar

def mig_v_2(M, m, R, disk, Gamma):
    g=interp1d(disk.R, disk.Omega, kind='linear', fill_value='extrapolate')
    omega=g(R)

    v_mig = 2 * Gamma /(m * R * omega)
    return v_mig


def alpha_bh(M, m, R, t_disc, N, disk, TT, wind, RD):
    Gamma = compute_torque_function(disk, m, M, TT, wind) 
    antitraps = myscript.anti_trap(disk, Gamma(disk.R)) 
    R_at = antitraps[0] if len(antitraps) > 0 else disk.Rmax

    N_R=1000
    radii=np.linspace(R_at, R, N_R)
    dR=(R_at-R)/N_R

    integral=0
    integral_arr=[]

    nbh = N/(4/3 * np.pi * disk.Rmax**3)

    for r in radii:
        fcap=f_cap(M, m, r, t_disc, N, disk)
        R_pdf=radial_pdf(M, r, disk.Rmax, N, RD)
        inner = fcap * nbh * R_pdf * dR # * 4*np.pi * r**2 
        integral += inner
        integral_arr.append(integral)

    a_bh=1/(t_disc*365*24*60*60) * integral
    abh_arr=1/(t_disc*365*24*60*60) * np.array(integral_arr)

    return a_bh, abh_arr

def phi_m(m, BIMF):
    if BIMF=='Tagawa':
        pdf=imf.Salpeter(alpha=2.3, mmin=0.1, mmax=140).__call__(m/ct.MSun)
    elif BIMF=='Vaccaro':
        mass_sec=np.genfromtxt("BHs_single_Zsun_rapid_nospin.dat",usecols=(0),skip_header=3,unpack=True)
        r=rv_histogram(np.histogram(mass_sec, bins=100))
        pdf=r.pdf(m/ct.MSun)
    elif BIMF=='PY':
        pdf=1
    return pdf

def sigma_bh(M, R, t_disc, N, disk, TT, wind, BIMF, RD):
    Mbh=M

    if BIMF=='Tagawa':
            bh_min=5
            bh_max=15

    elif BIMF=='Vaccaro':
    #Actually from Iorio et al 2023, but file provided by MP Vaccaro
        mass_sec=np.genfromtxt("BHs_single_Zsun_rapid_nospin.dat",usecols=(0),skip_header=3,unpack=True)
        bh_min=np.min(mass_sec)
        bh_max=np.max(mass_sec)

    elif BIMF=='PY':
        bh_min=10
        bh_max=10

    N_draws=int(1e3)

    integral=0

    integral_arr=np.zeros(1000)

    print(f'Beginning Sigma_bh integral...')
    for i in range(1, N_draws):
        print(f'alpha integral {i}', end='\r')
        m=mass_draw(BIMF)*ct.MSun
        Gamma = compute_torque_function(disk, m, M, TT, wind)(R)
        alpha, abh_arr=alpha_bh(Mbh, m, R, t_disc, N, disk, TT, wind, RD)

        v_gw=gw_v(Mbh, m, R)
        v_mig=mig_v_2(M, m, R, disk, Gamma)
        v_r=np.abs(v_gw+v_mig)

        # phim=phi_m(m, BIMF)

        inner= alpha  * 1/v_r #* phim
        inner_arr= abh_arr * 1/v_r
        integral+=inner
        integral_arr+=inner_arr

    sig_bh=1/(2*np.pi*R) * (bh_max-bh_min)/N_draws * integral
    sig_bh_arr=1/(2*np.pi*R) * (bh_max-bh_min)/N_draws * np.array(integral_arr)

    return sig_bh, sig_bh_arr

def sigma_bh_PY(M, R, t_disc, N, disk, TT, wind, BIMF, RD):
    Mbh=M
    m=10*ct.MSun

    Gamma = compute_torque_function(disk, m, M, TT, wind)(R)
    alpha, abh_arr=alpha_bh(Mbh, m, R, t_disc, N, disk, TT, wind, RD)

    v_gw=gw_v(Mbh, m, R)
    v_mig=mig_v_2(M, m, R, disk, Gamma)
    v_r=np.abs(v_gw+v_mig)
    sig_bh=1/(2*np.pi*R) * alpha * 1/v_r
    sig_bh_arr=1/(2*np.pi*R) * abh_arr * 1/v_r
    return sig_bh, sig_bh_arr

def t_enc(M, m, R, disk, sig_bh):
    r_H=R * (m / (3. * M))**(1./3.)

    f=interp1d(disk.R, disk.h, kind='linear', fill_value='extrapolate')
    h=f(R)

    g=interp1d(disk.R, disk.Omega, kind='linear', fill_value='extrapolate')
    omega=g(R)

    t_enc=1/(0.75 * sig_bh * omega * r_H**2 * np.minimum(1., r_H/h) )
    return t_enc

def R_GW(M, m, f):
    Mtot=M+m
    r_gw=(np.pi * np.pi * f * f / (ct.G * Mtot))**(-1/3)
    return r_gw

def N_enc(M, m, R, disk, sig_bh, TT, wind):
    R_EMRI=R_GW(M, m, f=0.001)
    N_R=1000
    radii=np.linspace(R_EMRI, R, N_R)
    dR=(R-R_EMRI)/N_R

    N_enc=0

    Gamma = compute_torque_function(disk, m, M, TT, wind)(R)

    for r in radii:
        v_gw=gw_v(M, m, r)
        v_mig=mig_v_2(M, m, R, disk, Gamma)
        v_r=np.abs(v_gw+v_mig)
        t_e=t_enc(M, m, r, disk, sig_bh)
        inner=dR*1/(v_r * t_e)
        N_enc+=inner
    return N_enc

# BIMF='Vaccaro'
# RD='Rom'
# wind='On'
# t_disc=1e7

# filename=f'/Users/pmxks13/PhD/EMRIs_test/EMRI_Rates_Timescale_Test/{BIMF}/{RD}/le_0.01/Mbh_1.0e+06/SG/alpha_0.1/spin_0.9/Tdisk_10.0/wind_{wind}/EMRIs_G23_timescales.txt'

# params, data = load_file(Path(filename))

# MSMBH=params['M_SMBH']
# alpha=params['alpha']
# TT=params['torque_type']
# le=0.01
# N=params['N']
# Rg=MSMBH*ct.MSun * ct.G /(ct.c*ct.c)

# disk = pagn.SirkoAGN(Mbh=MSMBH*ct.MSun, alpha=alpha, le=le)
# disk.solve_disk()

# Rmax = disk.Rmax
# Rmin=disk.Rmin

# f=interp1d(disk.R, disk.h, kind='linear', fill_value='extrapolate')
# h=f(1e3*Rg)

# t_align=jscript.T_align(disk, MSMBH*ct.MSun, 10*ct.MSun, 1, h, 1e3*Rg)
# print(t_align)

# print(f'Rmin: {Rmin/Rg} Rg, Rmax: {Rmax/Rg} Rg')

# sig_bh, sig_bh_arr=sigma_bh(MSMBH*ct.MSun, Rmin, t_disc, N, disk, TT, wind, BIMF, RD)

# radii=np.linspace(Rmin, Rmax, len(sig_bh_arr))
# sig_inter=interp1d(radii, sig_bh_arr, kind='linear', fill_value='extrapolate')
# print(sig_bh, sig_inter(Rmax))

# t_e=t_enc(MSMBH*ct.MSun, 10*ct.MSun, 1000*Rg, disk, sig_bh)
# print(f't_enc: {t_e/(3600*24*365*1e6):.1e} Myr')

# for i in range(0, len(data['m1/Msun,'])):
#         print(i)
#         m2=data['m1/Msun,'][i]
#         t_align_file=data['t_align/Myr,'][i]
#         r=data['r0/Rg,'][i]
#         cos_i=data['cos_i,'][i]
#         r0=r*Rg
#         t0 = 0

#         n=1e3*N

#         t_vrr=timescale_VRR(MSMBH*ct.MSun, m2*ct.MSun, n, r*Rg)

#         f=interp1d(disk.R, disk.h, kind='linear', fill_value='extrapolate')
#         h=f(r0)
#         t_align = jscript.T_align(disk, MSMBH*ct.MSun, m2*ct.MSun, cos_i, h, r0)
#         sig_bh=sig_inter(r0)
#         n_enc=N_enc(MSMBH*ct.MSun, m2*ct.MSun, r0, disk, sig_bh)
#         t_e=t_enc(MSMBH*ct.MSun, m2*ct.MSun, r0, disk, sig_bh)
#         print(f'mbh: {m2} MSun, t_enc: {t_e/(3600*24*365*1e6):.1e} Myr, t_align: {t_align/(3600*24*365*1e6):.1e}Myr, t_vrr:{t_vrr/(3600*24*365*1e6):.1e}Myr, N_enc: {n_enc}')