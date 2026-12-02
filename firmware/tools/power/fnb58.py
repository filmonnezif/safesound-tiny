# Minimal FNIRSI FNB58 reader (protocol from baryluk/fnirsi-usb-power-data-logger): 100 samples/s of V, A
import usb.core, usb.util, time, threading
class FNB58:
    def __init__(self):
        self.lock=threading.Lock(); self.n=0; self.e=0.0; self.v=0.0; self.a=0.0; self.vmin=9; self.vmax=0; self.pmax=0; self.reinits=0
        self._open()
        threading.Thread(target=self._run, daemon=True).start()
    def _open(self):
        d=usb.core.find(idVendor=0x2e3c, idProduct=0x5558)
        if d is None: raise SystemExit("FNB58 not found: connect the meter's PC (micro-USB) port to the laptop")
        # touch only the HID interface: no device reset, no set_configuration, leave its disk/serial interfaces alone
        cfg=d.get_active_configuration()
        hid=[i for i in cfg if i.bInterfaceClass==3][0]
        if d.is_kernel_driver_active(hid.bInterfaceNumber): d.detach_kernel_driver(hid.bInterfaceNumber)
        usb.util.claim_interface(d, hid.bInterfaceNumber)
        f=lambda dr: usb.util.find_descriptor(hid, custom_match=lambda e: usb.util.endpoint_direction(e.bEndpointAddress)==dr)
        self.o,self.i=f(usb.util.ENDPOINT_OUT),f(usb.util.ENDPOINT_IN)
        for p in (b"\xaa\x81"+b"\0"*61+b"\x8e", b"\xaa\x82"+b"\0"*61+b"\x96", b"\xaa\x82"+b"\0"*61+b"\x96"): self.o.write(p)
        time.sleep(0.1)
    def _run(self):
        nxt=time.time()+1
        while True:
            try: data=self.i.read(64, timeout=2000)
            except usb.core.USBError:
                self.reinits+=1; time.sleep(0.2)
                try:   # first just restart the stream on the same connection
                    for p in (b"\xaa\x81"+b"\0"*61+b"\x8e", b"\xaa\x82"+b"\0"*61+b"\x96", b"\xaa\x82"+b"\0"*61+b"\x96"): self.o.write(p, timeout=500)
                except Exception:
                    try: self._open()
                    except Exception: pass
                continue
            if data[1]==0x04:
                with self.lock:
                    for k in range(4):
                        o=2+15*k
                        v=int.from_bytes(bytes(data[o:o+4]),'little')/1e5; a=int.from_bytes(bytes(data[o+4:o+8]),'little')/1e5
                        self.n+=1; self.e+=v*a*0.01; self.v+=v; self.a+=a; self.pmax=max(self.pmax,v*a)
                        self.vmin=min(self.vmin,v); self.vmax=max(self.vmax,v)
            if time.time()>=nxt: nxt=time.time()+1; self.o.write(b"\xaa\x83"+b"\0"*61+b"\x9e")
    def snap(self):  # cumulative: samples, energy J, sum V, sum A
        with self.lock: return self.n,self.e,self.v,self.a
if __name__=="__main__":
    m=FNB58(); time.sleep(1); s0=m.snap()
    for _ in range(5):
        time.sleep(1); s=m.snap(); n=s[0]-s0[0]
        print(f"{n} samples/s  {(s[2]-s0[2])/n:.4f} V  {1000*(s[3]-s0[3])/n:.2f} mA  {1000*(s[1]-s0[1]):.1f} mW"); s0=s
