"""Inspection only: operate on the latest confirmed training folder."""
import numpy as np
import pygame as pg
from scipy.io import wavfile
from scipy.signal.windows import hann
from .directions import coefficients
from .showcase import heatmap
from .gothic import label,AQUA,GOLD,SILVER
from .voice_profile import WORDS,N

def plot(folder,i):
    word=WORDS[i%4]
    rate,x=wavfile.read(folder/f'{word}-{i//4}.wav')
    if rate!=16000 or x.ndim!=1:raise ValueError('Invalid WAV')
    level=np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(np.pad(x,1024),2048)[::512]**2,axis=1))
    active=np.flatnonzero(level>level.max()*10**(-25/20))
    a=x[512*active[0]:512*(active[-1]+1)] if len(active) else x
    a=np.pad(a[:32000],(0,max(0,32000-len(a))))
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(a,200),400)[::160]
    mag=np.abs(np.fft.rfft(frames*hann(400,sym=False),axis=1)).T
    value=np.clip(1+20*np.log10(np.maximum(mag,1e-8)/max(1e-8,mag.max()))/80,0,1)
    rgb=np.asarray([9,19,35]+value[::-1,:,None]*[86,214,184],dtype='uint8')
    surf=pg.Surface((828,512))
    surf.fill((9,17,30))
    def head(msg,y):label(surf,msg,414,y,17,SILVER)
    def matrix(data,y):
        img=pg.surfarray.make_surface(data.transpose(1,0,2))
        surf.blit(pg.transform.smoothscale(img,(800,83)),(14,y))
    label(surf,f'{word.upper()}    /    Take {i//4+1} of {N}     /     Training audio',414,21,21,GOLD)
    head('Waveform      0 - 2 s',56)
    blocks=a.reshape(800,-1)/max(1e-6,np.abs(a).max())
    for j,b in enumerate(blocks):
        pg.draw.line(surf,AQUA,(14+j,114-int(b.max()*39)),(14+j,114-int(b.min()*39)))
    head('STFT      0 - 2 s    /    0 - 8 kHz    /    -80 to 0 dB',177)
    matrix(rgb,196)
    head('Mean magnitude      0 - 8 kHz',302)
    avg=mag.mean(1)
    pg.draw.lines(surf,GOLD,False,[(14+j*3.99,394-71*v/max(1e-8,avg.max())) for j,v in enumerate(avg)],2)
    head('MFCC      13 coefficients    /    0 - 2 s',414)
    matrix(heatmap(coefficients(x)),428)
    return surf

