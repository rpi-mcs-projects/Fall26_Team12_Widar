"""Strict classic-PCAP / old Nexmon BCM4366 decoder for the supplied ReWiS files.

Reads directly from ZIP members. No extraction of the multi-GB archive is needed.
Floating-point mantissa/exponent layout follows the official Nexmon reference:
https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/matlab/unpack_float.c
Source inspected at commit a9d2a2fb5d93b555d53fa8cea2756280345103fd.

We retain mathematical mantissa*2**signed_exponent rather than the reference's
int32 output post-shift (which can overflow). No per-packet autoscaling is used.
Scaling is arbitrary receiver units, not calibrated RF voltage or RSSI.
"""
from collections import Counter
import hashlib
import io
import struct
import numpy as np


def unpack_4366(words):
    w=np.asarray(words,dtype=np.uint32)
    exponent=(w & 63).astype(np.int32)
    exponent=np.where(exponent>=32,exponent-64,exponent)
    real=((w>>18)&2047).astype(float)
    imag=((w>>6)&2047).astype(float)
    real=np.where(w & (1<<29),-real,real)
    imag=np.where(w & (1<<17),-imag,imag)
    return np.ldexp(real,exponent)+1j*np.ldexp(imag,exponent)


def active_tones(bandwidth):
    """FFT-order occupied-tone indices, excluding DC and guard tones.

    The 20 MHz PRIMARY mask is legacy -26..-1,+1..+26, including nominal
    pilot positions. This is a declared selection, not proof of PHY frame type
    or of the old midterm loader's mask. The alternative HT/VHT 52-data-tone
    selection is returned separately by the decoder for sensitivity analysis.
    Pilot removal is an explicit optional sensitivity, not hidden.
    """
    if bandwidth==20:
        signed=np.r_[np.arange(-26,0),np.arange(1,27)]
        pilots=np.array([-21,-7,7,21])
        nfft=64
    elif bandwidth==80:
        signed=np.r_[np.arange(-122,-1),np.arange(2,123)]
        pilots=np.array([-103,-75,-39,-11,11,39,75,103])
        nfft=256
    else:raise ValueError('Only supplied 20/80 MHz captures are supported')
    return signed % nfft,signed,np.isin(signed,pilots)


def udp_payload(frame):
    if len(frame)<14 or frame[12:14]!=b'\x08\x00':
        raise ValueError('Expected Ethernet IPv4 packet')
    ip=frame[14:]
    ihl=(ip[0]&15)*4
    if ip[0]>>4!=4 or ihl<20 or len(ip)<ihl+8 or ip[9]!=17:
        raise ValueError('Expected complete IPv4/UDP packet')
    if struct.unpack_from('>H',ip,6)[0]&0x3fff:
        raise ValueError('Fragmented packets are not supported')
    length=struct.unpack_from('>H',ip,2)[0]
    if len(ip)!=length:raise ValueError('IPv4 length mismatch')
    udp=ip[ihl:]
    source,destination,udp_length,_=struct.unpack_from('>HHHH',udp)
    if destination!=5500 or udp_length!=len(udp):
        raise ValueError('Expected Nexmon UDP port 5500 / exact length')
    if ip[12:16]!=b'\x0a\x0a\x0a\x0a':
        raise ValueError('Unexpected Nexmon source address')
    return udp[8:]


def decode_bytes(data,bandwidth):
    """Return separated (MAC, core, spatial-stream, chanspec, chip) records."""
    handle=io.BytesIO(data)
    global_header=handle.read(24)
    magics={b'\xd4\xc3\xb2\xa1':('<',1e6),b'\xa1\xb2\xc3\xd4':('>',1e6),
            b'\x4d\x3c\xb2\xa1':('<',1e9),b'\xa1\xb2\x3c\x4d':('>',1e9)}
    if len(global_header)!=24 or global_header[:4] not in magics:
        raise ValueError('Expected classic PCAP, not PCAPNG')
    endian,resolution=magics[global_header[:4]]
    _,_,_,_,snaplen,linktype=struct.unpack(endian+'HHIIII',global_header[4:])
    if linktype!=1:raise ValueError('Only Ethernet link type 1 is supported')
    indices,signed,pilots=active_tones(bandwidth)
    nfft=int(bandwidth*3.2)
    groups={};packet_count=0
    while True:
        header=handle.read(16)
        if not header:break
        if len(header)!=16:raise ValueError('Truncated PCAP record header')
        sec,fraction,captured,original=struct.unpack(endian+'IIII',header)
        if captured!=original or captured>snaplen or fraction>=resolution:
            raise ValueError('Truncated or invalid capture record')
        frame=handle.read(captured)
        if len(frame)!=captured:raise ValueError('Truncated packet')
        payload=udp_payload(frame)
        # Old ReWiS format: 4-byte magic + MAC6 + seq2 + core/stream2 + chanspec2 + chip2.
        if len(payload)!=18+4*nfft or payload[:4]!=b'\x11'*4:
            raise ValueError('Unexpected old-Nexmon header or bandwidth/CSI length')
        mac=payload[4:10].hex(':')
        seq,core_stream,chanspec,chip=struct.unpack_from('<HHHH',payload,10)
        core=core_stream&7;stream=(core_stream>>3)&7
        if core_stream&~63:raise ValueError('Unexpected core/spatial-stream bit layout')
        expected_bw=0x1000 if bandwidth==20 else 0x2000
        if (chanspec&0x3800)!=expected_bw or (chanspec&0xc000)!=0xc000:
            raise ValueError('Chanspec bandwidth/band disagrees with selected file')
        if chip!=0x006a:raise ValueError('Unexpected ReWiS BCM4366 wire chip identifier')
        key=(mac,core,stream,chanspec,chip)
        group=groups.setdefault(key,dict(seconds=[],fractions=[],sequence=[],words=[]))
        group['seconds'].append(sec);group['fractions'].append(fraction)
        group['sequence'].append(seq)
        group['words'].append(np.frombuffer(payload,dtype='<u4',offset=18).copy())
        packet_count+=1
    result=[]
    for key,g in sorted(groups.items()):
        sec=np.array(g['seconds'],np.int64);frac=np.array(g['fractions'],np.int64)
        # Subtract seconds as integers first; avoid Unix-timestamp float precision loss.
        t=(sec-sec[0]).astype(float)+(frac-frac[0])/resolution
        words=np.stack(g['words']);full_csi=unpack_4366(words);csi=full_csi[:,indices]
        dt=np.diff(t)
        center_channel=key[3]&255
        sequence=np.array(g['sequence'],np.uint16)
        unique_times,counts=np.unique(t,return_counts=True)
        decoded=dict(timestamps=t,csi=csi,sequence=sequence,signed_tones=signed,
            pilot_mask=pilots,metadata=dict(mac=key[0],core=key[1],spatial_stream=key[2],
                chanspec=key[3],chip_wire_id=key[4],bandwidth_mhz=bandwidth,
                center_channel=center_channel,carrier_hz=(5000+5*center_channel)*1e6,
                capture_start_seconds=int(sec[0]),capture_start_fraction=int(frac[0]),
                timestamp_resolution=resolution,packets=len(t),pcap_total_packets=packet_count,
                nfft=nfft,occupied_tones=len(indices),includes_pilots=True,
                duration_seconds=float(t[-1]),mean_rate_hz=(len(t)-1)/t[-1],
                median_interval_seconds=float(np.median(dt)),
                max_gap_seconds=float(dt.max()),nonpositive_intervals=int(np.sum(dt<=0)),
                repeated_timestamp_values=int(np.sum(counts>1)),
                sequence_duplicate_adjacent=int(np.sum(np.diff(sequence.astype(np.int64))==0)),
                float_format='11 magnitude bits + sign per I/Q; signed 6-bit exponent; ldexp; no autoscale',
                tone_selection_policy='legacy52' if bandwidth==20 else 'VHT242',
                pcap_sha256=hashlib.sha256(data).hexdigest()))
        if bandwidth==20:
            alternate=np.r_[np.arange(-28,0),np.arange(1,29)]
            alternate=alternate[~np.isin(alternate,[-21,-7,7,21])]
            decoded['ht20_data_csi']=full_csi[:,alternate%64]
        result.append(decoded)
    if not result:raise ValueError('No decoded CSI packets')
    return result
