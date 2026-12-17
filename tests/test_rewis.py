import io
import math
import struct
import unittest
import numpy as np
from widar.rewis_decode import unpack_4366,active_tones,decode_bytes
from widar.widar_core import uniform_power


def word(real,imag,exponent):
    return ((int(real<0)<<29) | (int(imag<0)<<17) |
        (abs(real)<<18) | (abs(imag)<<6) | (exponent&63))


def fixture(core_count=1):
    global_header=b'\xd4\xc3\xb2\xa1'+struct.pack('<HHIIII',2,4,0,0,65535,1)
    records=[]
    for sample in range(4):
        for core in range(core_count):
            csi=np.array([word(3,-5,-2)]*64,dtype='<u4').tobytes()
            payload=b'\x11'*4+bytes.fromhex('001122334455')+struct.pack('<HHHH',sample<<4,core,0xd024,0x006a)+csi
            udp=struct.pack('>HHHH',5500,5500,8+len(payload),0)+payload
            ip=bytes([0x45,0])+struct.pack('>HHHBBH',20+len(udp),1,0,64,17,0)+bytes([10,10,10,10,255,255,255,255])+udp
            ethernet=b'\xff'*6+b'NEXMON'+b'\x08\x00'+ip
            records.append(struct.pack('<IIII',100,sample*11000+core,len(ethernet),len(ethernet))+ethernet)
    return global_header+b''.join(records)


class RewisTests(unittest.TestCase):
    def test_known_sign_exponent_and_unused_phy_bits(self):
        words=np.array([word(3,-5,-2),word(-2047,2047,3),word(1,0,-32),word(0,-1,31)],np.uint32)
        expected=np.array([.75-1.25j,-16376+16376j,2.**-32,-1j*2.**31])
        np.testing.assert_array_equal(unpack_4366(words),expected)
        np.testing.assert_array_equal(unpack_4366(words | np.uint32(3<<30)),expected)

    def test_vector_decoder_against_scalar_math(self):
        rng=np.random.default_rng(43)
        words=rng.integers(0,2**32,size=1000,dtype=np.uint32)
        def scalar(value):
            bits=f'{int(value):032b}'
            real_sign=-1 if bits[2]=='1' else 1
            imag_sign=-1 if bits[14]=='1' else 1
            real_mantissa=int(bits[3:14],2)
            imag_mantissa=int(bits[15:26],2)
            exponent=int(bits[26:],2)
            if exponent>=32:exponent-=64
            return complex(real_sign*math.ldexp(real_mantissa,exponent),
                           imag_sign*math.ldexp(imag_mantissa,exponent))
        np.testing.assert_array_equal(unpack_4366(words),[scalar(w) for w in words])

    def test_occupied_subcarriers_and_pilot_counts(self):
        for bw,total,pilot_count in [(20,52,4),(80,242,8)]:
            indices,signed,pilots=active_tones(bw)
            self.assertEqual(len(indices),total);self.assertEqual(pilots.sum(),pilot_count)
            self.assertNotIn(0,signed);self.assertEqual(len(set(indices)),total)

    def test_constructed_pcap_and_timestamp_recovery(self):
        result=decode_bytes(fixture(),20)
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(result[0]['timestamps'],[0,.011,.022,.033])
        np.testing.assert_array_equal(result[0]['csi'],np.full((4,52),.75-1.25j))
        self.assertEqual(result[0]['metadata']['carrier_hz'],5.18e9)
        self.assertEqual(result[0]['ht20_data_csi'].shape,(4,52))

    def test_multiple_cores_are_never_interleaved(self):
        result=decode_bytes(fixture(2),20)
        self.assertEqual(len(result),2)
        self.assertEqual([r['metadata']['core'] for r in result],[0,1])
        self.assertEqual([r['metadata']['packets'] for r in result],[4,4])

    def test_corrupt_truncated_and_wrong_bandwidth_fail(self):
        good=fixture()
        with self.assertRaises(ValueError):decode_bytes(good[:-1],20)
        bad=bytearray(good);bad[24+16+42]=0
        with self.assertRaises(ValueError):decode_bytes(bad,20)
        with self.assertRaises(ValueError):decode_bytes(good,80)

    def test_power_interpolation_ignores_arbitrary_common_packet_phase(self):
        rng=np.random.default_rng(42)
        t=np.cumsum(rng.uniform(.009,.012,200))
        amplitude=np.array([1.,2.,3.])
        h=np.exp(1j*rng.uniform(-np.pi,np.pi,(len(t),1)))*amplitude
        _,power,_,metadata=uniform_power(t,h)
        np.testing.assert_allclose(power,np.broadcast_to(amplitude**2,power.shape),rtol=1e-13,atol=1e-13)
        self.assertIn('power before',metadata['resampling'])


if __name__=='__main__':unittest.main()
