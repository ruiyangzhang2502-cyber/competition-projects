"""1976 lower standard-atmosphere approximation, geometric height 0..86 km.
Source: NASA-TM-X-74335 / NTRS 19770009539; hydrostatic dry-air layers.
Constant molecular mass/composition is a simplification near 80..86 km;
not the full upper-atmosphere composition model and not local weather.
"""
import math
import bisect
G0=9.80665
R_AIR=287.05287
GAMMA_AIR=1.4
GEOPOTENTIAL_RADIUS_M=6356766.0
GEOMETRIC_MIN_M=0.0
GEOMETRIC_MAX_M=86000.0
BASE_H_M=(0.,11000.,20000.,32000.,47000.,51000.,71000.,84852.)
LAPSE_K_M=(-.0065,0.,.001,.0028,0.,-.0028,-.002)
_T=[288.15];_P=[101325.]
for i,L in enumerate(LAPSE_K_M):
 d=BASE_H_M[i+1]-BASE_H_M[i];tb=_T[-1];pb=_P[-1];t=tb+L*d
 pressure=pb*math.exp(-G0*d/(R_AIR*tb)) if L==0 else pb*(t/tb)**(-G0/(R_AIR*L))
 _T.append(t);_P.append(pressure)
BASE_T_K=tuple(_T);BASE_P_PA=tuple(_P)

def _height(h):
 h=float(h)
 if not math.isfinite(h) or h<GEOMETRIC_MIN_M or h>GEOMETRIC_MAX_M:raise ValueError('Atmosphere requires geometric height 0..86000 m')
 return h

def geopotential_height(h):
 h=_height(h);return GEOPOTENTIAL_RADIUS_M*h/(GEOPOTENTIAL_RADIUS_M+h)

def atmosphere(h):
 h=_height(h);H=geopotential_height(h);i=min(bisect.bisect_right(BASE_H_M,H)-1,len(LAPSE_K_M)-1)
 L=LAPSE_K_M[i];d=H-BASE_H_M[i];T=BASE_T_K[i]+L*d;pb=BASE_P_PA[i];tb=BASE_T_K[i]
 P=pb*math.exp(-G0*d/(R_AIR*tb)) if L==0 else pb*(T/tb)**(-G0/(R_AIR*L))
 return {'rho_kg_m3':P/(R_AIR*T),'temperature_K':T,'pressure_Pa':P,'sound_speed_m_s':math.sqrt(GAMMA_AIR*R_AIR*T),'geometric_height_m':h,'geopotential_height_m':H,'layer_index':i}

def gravity(h,surface_g=9.81,radius_m=6371000.):
 h=float(h)
 if not all(math.isfinite(x) for x in [h,surface_g,radius_m]) or h<0 or surface_g<0 or radius_m<=0:raise ValueError('Invalid gravity arguments')
 return surface_g*(radius_m/(radius_m+h))**2
