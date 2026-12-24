"""Render a silent MJPEG AVI walkthrough from the actual local artifacts (Pillow required)."""
from pathlib import Path
import io, json, struct, sys
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/"demo"/"TensorLab-demo.avi"
out.parent.mkdir(parents=True,exist_ok=True)
evidence=root/"examples/release-verification"
suite=json.loads((evidence/"portable/suite.json").read_text())
pre=json.loads((evidence/"preflight.json").read_text())
scale=json.loads((root/"examples/local-scaling/scale.json").read_text())
seq=json.loads((root/"examples/local-profiling/seq/profile.json").read_text())
rnd=json.loads((root/"examples/local-profiling/random/profile.json").read_text())
text=(evidence/"tests.txt").read_text(encoding="utf-16" if (evidence/"tests.txt").read_bytes().startswith(b"\xff\xfe") else "utf-8")
import re
total=int(re.search(r"Ran (\d+) tests",text)[1])
skips=int(re.search(r"skipped=(\d+)",text)[1])
def metric(case,name):return next(x["median"] for x in suite["aggregates"] if x["case"]==case and x["metric"]==name)
W,H=1280,720
bg="#0B1422"; panel="#142336"; white="#F1F5F9"; muted="#B0C2D4"; mint="#61E5C2"; blue="#72A6F8"; amber="#F4C471"
FONT=Path("C:/Windows/Fonts")
def font(n,b=False):
    try:return ImageFont.truetype(str(FONT/("segoeuib.ttf" if b else "segoeui.ttf")),n)
    except OSError:return ImageFont.truetype("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf",n)
frames=[]
def canvas(section,title,sub):
    im=Image.new("RGB",(W,H),bg); d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,8),fill=mint)
    d.text((60,34),"TENSORLAB   /   v1.0 RELEASE CANDIDATE",font=font(22,True),fill=mint)
    d.text((60,85),title,font=font(46,True),fill=white)
    d.text((62,155),sub,font=font(24),fill=muted)
    d.line((60,648,1220,648),fill="#33445A",width=2)
    d.text((60,665),"LOCAL EVIDENCE WALKTHROUGH  •  NO LIVE GPU CLAIMS",font=font(18,True),fill=muted)
    d.text((1120,665),section,font=font(19,True),fill=mint)
    frames.append(im)
    return im,d
def box(d,x,y,w,h,title,lines,accent=mint):
    d.rounded_rectangle((x,y,x+w,y+h),radius=16,fill=panel,outline="#30435B",width=2)
    d.text((x+20,y+18),title,font=font(27,True),fill=accent)
    for i,l in enumerate(lines):d.text((x+20,y+61+i*35),l,font=font(22),fill=white)
def arrow(d,x,y,x2,y2):
    d.line((x,y,x2,y2),fill=blue,width=4)
    if x2>x:d.polygon(((x2,y2),(x2-13,y2-8),(x2-13,y2+8)),fill=blue)
    elif y2>y:d.polygon(((x2,y2),(x2-8,y2-13),(x2+8,y2-13)),fill=blue)
im,d=canvas("01 / 06","AI performance, measured.","An experimental infrastructure lab from workload execution to CI/CD.")
box(d,60,222,555,180,"BENCHMARK",["Training & inference • FP32 / AMP","Dataset I/O • batching • latency"])
box(d,665,222,555,180,"OPERATE",["FastAPI • Docker • Kubernetes","Prometheus • Grafana"])
box(d,60,426,555,180,"VALIDATE",[f"{total-skips} tests passed · {skips} skipped",f"{len(suite['trials'])} fresh portable jobs passed"])
box(d,665,426,555,180,"HARDWARE",[pre["hardware"]["gpus"][0]["name"],"4096 MiB VRAM detected; CUDA pending"],amber)
im,d=canvas("02 / 06","System architecture","Configured components; live container and cluster deployment remain pending.")
box(d,60,242,260,132,"CLI / FastAPI",["Validated jobs"])
box(d,360,242,260,132,"Execution",["Docker / K8s"])
box(d,660,242,260,132,"PyTorch",["CPU / CUDA"])
box(d,960,242,260,132,"Artifacts",["JSON / CSV"])
for x in (320,620,920):arrow(d,x,308,x+40,308)
box(d,60,433,350,130,"Prometheus",["Controller metrics"])
box(d,465,433,350,130,"Grafana",["Dashboard"])
box(d,870,433,350,130,"CI/CD",["Regression / delivery"])
arrow(d,190,374,190,433); arrow(d,410,497,465,497); arrow(d,1090,374,1090,433)
im.save(root/"docs/architecture.png")
im,d=canvas("03 / 06","Portable benchmark completed","Fresh v1.0 results • 3 repeats per case • mock service, not GPU inference")
left=metric("mock-single","completed_rps"); right=metric("mock-batched","completed_rps")
for y,l,v,col in [(250,"Single-request batch",left,blue),(395,"Dynamic batching",right,mint)]:
    d.text((62,y),l,font=font(26,True),fill=white)
    d.rounded_rectangle((62,y+43,1000,y+104),radius=10,fill=panel)
    d.rounded_rectangle((62,y+43,62+int(938*v/600),y+104),radius=10,fill=col)
    d.text((1030,y+52),f"{v:.1f} rps",font=font(27,True),fill=col)
d.text((62,562),f"P95: {metric('mock-single','p95_latency_ms'):.2f} ms single  |  {metric('mock-batched','p95_latency_ms'):.2f} ms batched",font=font(25),fill=muted)
im,d=canvas("04 / 06","Scalability under an SLO","Historical v0.9 mock experiment · 100 ms latency gate · 24 actual trials")
for x,c in zip((60,665),scale["capacities"]):
    confirmed=c["confirmed_tested_rate_rps"]
    box(d,x,235,555,260,f"{c['workers']} worker"+("s" if c['workers']>1 else ""),
        [f"Exploratory target: {c['exploratory_rate_rps']:.0f} rps",f"Holdout passes: {c['holdout_passes']}/{c['holdout_trials']}",
         f"Confirmed: {confirmed:.0f} offered rps" if confirmed else "Confirmed: unconfirmed"],mint if confirmed else amber)
d.text((60,545),"The highest confirmed tested rate is not maximum sustainable capacity.",font=font(25),fill=muted)
im,d=canvas("05 / 06","Profiling data access","Historical v0.9 cProfile diagnostics • 8,192 buffered record reads")
a,b=seq["profiled_seconds"]*1000,rnd["profiled_seconds"]*1000
for y,l,v,col in [(250,"Sequential",a,blue),(395,"Seeded random",b,mint)]:
    d.text((62,y),l,font=font(26,True),fill=white)
    d.rounded_rectangle((62,y+43,1000,y+104),radius=10,fill=panel)
    d.rounded_rectangle((62,y+43,62+int(938*v/400),y+104),radius=10,fill=col)
    d.text((1030,y+52),f"{v:.1f} ms",font=font(27,True),fill=col)
d.text((62,562),"Profiler overhead and OS cache included; not physical disk speed.",font=font(25),fill=muted)
im,d=canvas("06 / 06","From benchmarks to CI/CD","Release-ready source and evidence; production and GPU validation are still pending.")
box(d,60,222,555,185,"LOCAL VERIFIED",[f"{total-skips} passed / {skips} skipped",f"{len(suite['trials'])} portable jobs passed","Compose + K8s static validation"])
box(d,665,222,555,185,"NEXT: REAL CUDA",["FP32 and mixed-precision suite","Trusted GPU regression runner","Live Docker / Kubernetes"],amber)
d.rounded_rectangle((60,443,1220,605),radius=16,fill="#122C31",outline=mint,width=2)
d.text((82,466),"Reproduce the evidence",font=font(28,True),fill=mint)
d.text((82,509),"py -m tensorlab.preflight results/preflight.json",font=font(25),fill=white)
d.text((82,551),"python -m tensorlab.suite run --spec suites/smoke.json ...",font=font(25),fill=white)
# Standard RIFF/MJPEG AVI, 2 fps, 7 seconds per slide. No audio track.
fps=2; hold=14
jpeg=[]
for frame in frames:
    b=io.BytesIO();frame.save(b,format="JPEG",quality=90,subsampling=0);jpeg.append(b.getvalue())
def chunk(tag,data):return tag+struct.pack("<I",len(data))+data+(b"\0" if len(data)%2 else b"")
def listchunk(tag,data):return chunk(b"LIST",tag+data)
n=len(jpeg)*hold; maxlen=max(map(len,jpeg))
avih=struct.pack("<14I",1000000//fps,maxlen*fps,0,0x10,n,0,1,maxlen,W,H,0,0,0,0)
strh=struct.pack("<4s4sIHH8I4h",b"vids",b"MJPG",0,0,0,0,1,fps,0,n,maxlen,0xFFFFFFFF,0,0,0,W,H)
strf=struct.pack("<IiiHH4sIiiII",40,W,H,1,24,b"MJPG",W*H*3,0,0,0,0)
hdrl=listchunk(b"hdrl",chunk(b"avih",avih)+listchunk(b"strl",chunk(b"strh",strh)+chunk(b"strf",strf)))
movi=bytearray();idx=bytearray()
for data in jpeg:
    for _ in range(hold):
        idx.extend(struct.pack("<4sIII",b"00dc",0x10,4+len(movi),len(data)))
        movi.extend(chunk(b"00dc",data))
body=b"AVI "+hdrl+listchunk(b"movi",movi)+chunk(b"idx1",idx)
out.write_bytes(b"RIFF"+struct.pack("<I",len(body))+body)
# Structural verification and full decoding of each unique frame.
assert len(strh)==56 and struct.unpack_from("<I",out.read_bytes(),4)[0]==out.stat().st_size-8
for data in jpeg:
    with Image.open(io.BytesIO(data)) as frame: frame.load();assert frame.size==(W,H)
print(f"{out.resolve()}: {n} frames, {n/fps:g} seconds, {out.stat().st_size} bytes")
