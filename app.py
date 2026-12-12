import sqlite3
from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import linprog

BASE = Path(__file__).resolve().parent
DB = BASE / "symbiolink.db"
st.set_page_config(page_title="SymbioLink | Discovery Lab", page_icon="♻️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ========== SymbioLink · Navy & Amber design system ==========
   Text colours (on white): ink #0F172A 17:1 · ink2 #334155 10:1 · ink3 #475569 7.6:1  (WCAG AAA)
   ============================================================= */
:root{
  --navy9:#0A1730; --navy8:#0F2548; --navy7:#173A6E; --blue:#2456A6;
  --amber:#F5A623; --amber-l:#F7C873; --amber-d:#B45309;
  --bg:#F4F6FA; --card:#FFFFFF; --line:#D3DBE8; --line-strong:#94A3B8;
  --ink:#0F172A; --ink2:#334155; --ink3:#475569;
}

/* ---------- Base ---------- */
.stApp{background:radial-gradient(900px 420px at 0% 0%,rgba(36,86,166,.07),transparent 60%),var(--bg);color:var(--ink);}
.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp button,
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,[data-testid="stMarkdownContainer"]{font-family:'Inter',-apple-system,'Segoe UI',Roboto,Arial,sans-serif;}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1500px;padding-top:1.4rem;padding-bottom:3rem;}

/* ---------- Main-area text ---------- */
[data-testid="stAppViewContainer"] .main h1,[data-testid="stMain"] h1,[data-testid="stAppViewContainer"] .main h2,[data-testid="stMain"] h2,[data-testid="stAppViewContainer"] .main h3,[data-testid="stMain"] h3,[data-testid="stAppViewContainer"] .main h4,[data-testid="stMain"] h4,[data-testid="stAppViewContainer"] .main h5,[data-testid="stMain"] h5{color:var(--ink);font-weight:700;letter-spacing:-.02em;}
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] p,[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] li,[data-testid="stMain"] [data-testid="stMarkdownContainer"] li{color:var(--ink2);font-size:1rem;line-height:1.65;}
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] strong,[data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] b,[data-testid="stMain"] [data-testid="stMarkdownContainer"] b{color:var(--ink);font-weight:700;}
[data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] p,[data-testid="stMain"] [data-testid="stWidgetLabel"] p,[data-testid="stAppViewContainer"] .main [data-testid="stWidgetLabel"] label,[data-testid="stMain"] [data-testid="stWidgetLabel"] label{color:var(--ink);font-weight:600;font-size:.95rem;}
[data-testid="stAppViewContainer"] .main [data-testid="stCaptionContainer"],[data-testid="stMain"] [data-testid="stCaptionContainer"],[data-testid="stAppViewContainer"] .main [data-testid="stCaptionContainer"] *,[data-testid="stMain"] [data-testid="stCaptionContainer"] *{color:var(--ink3);font-size:.9rem;}
[data-testid="stAppViewContainer"] .main [data-testid="stRadio"] label,[data-testid="stMain"] [data-testid="stRadio"] label,[data-testid="stAppViewContainer"] .main [data-testid="stCheckbox"] label,[data-testid="stMain"] [data-testid="stCheckbox"] label,[data-testid="stAppViewContainer"] .main [data-testid="stExpander"] summary,[data-testid="stMain"] [data-testid="stExpander"] summary,[data-testid="stAppViewContainer"] .main [data-testid="stExpander"] summary *,[data-testid="stMain"] [data-testid="stExpander"] summary *{color:var(--ink);}
.muted{color:var(--ink3)!important;font-size:.92rem;}
.small-muted{color:var(--ink3)!important;font-size:.88rem;line-height:1.6;}

/* ---------- Hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:20px;padding:42px 48px 42px 54px;margin-bottom:26px;
  background:radial-gradient(760px 300px at 100% 0%,rgba(245,166,35,.30),transparent 62%),linear-gradient(120deg,#0A1730 0%,#0F2548 52%,#1B4585 100%);
  border:1px solid rgba(255,255,255,.08);box-shadow:0 20px 44px rgba(10,23,48,.26);}
.hero::before{content:"";position:absolute;inset:0;pointer-events:none;
  background-image:linear-gradient(rgba(255,255,255,.055) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.055) 1px,transparent 1px);
  background-size:38px 38px;-webkit-mask-image:linear-gradient(90deg,transparent 15%,#000 100%);mask-image:linear-gradient(90deg,transparent 15%,#000 100%);}
.hero::after{content:"";position:absolute;left:0;top:0;bottom:0;width:7px;background:linear-gradient(180deg,#F5A623,#F7C873);}
.hero>*{position:relative;z-index:1;}
[data-testid="stAppViewContainer"] .main .hero h1,[data-testid="stMain"] .hero h1{color:#FFFFFF!important;font-size:2.5rem;font-weight:800;line-height:1.12;letter-spacing:-.035em;margin:8px 0 12px;}
[data-testid="stAppViewContainer"] .main .hero p,[data-testid="stMain"] .hero p{color:#E4EAF6!important;font-size:1.08rem;line-height:1.65;max-width:800px;margin:0;}
[data-testid="stAppViewContainer"] .main .hero .eyebrow,[data-testid="stMain"] .hero .eyebrow{color:#F7C873!important;font-size:.8rem;font-weight:700;letter-spacing:.15em;text-transform:uppercase;}

/* ---------- Cards ---------- */
.metric,.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 2px 10px rgba(15,37,72,.05);
  transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease;}
.metric{padding:20px 22px;min-height:124px;border-top:4px solid var(--amber);}
.panel{padding:20px 24px;}
.metric:hover,.panel:hover{transform:translateY(-3px);border-color:#9DB2D3;box-shadow:0 14px 30px rgba(15,37,72,.12);}
.metric .label{font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--ink3);}
.metric .value{font-size:2.1rem;font-weight:800;color:var(--navy8);margin-top:8px;line-height:1.1;letter-spacing:-.02em;}
.metric .note{font-size:.88rem;color:var(--ink3);margin-top:6px;}
.panel p{margin:.25rem 0;}
.section-title{font-size:1.3rem;font-weight:800;color:var(--ink);margin:10px 0 4px;letter-spacing:-.02em;}
.section-title::before{content:"";display:inline-block;width:5px;height:1.05em;background:var(--amber);border-radius:3px;margin-right:11px;vertical-align:-.17em;}
.section-sub{font-size:.98rem;color:var(--ink3);margin-bottom:16px;}
.pill{display:inline-block;background:#FEF3C7;color:#78350F;border:1px solid #FCD34D;border-radius:99px;padding:5px 12px;font-size:.82rem;font-weight:700;}
.footer{text-align:center;color:var(--ink3);font-size:.82rem;letter-spacing:.06em;padding:30px 0 6px;}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0A1730 0%,#0F2548 65%,#143565 100%);border-right:3px solid var(--amber);}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#FFFFFF!important;font-weight:800;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] li,[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] *{color:#F1F5FB;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{color:#BCCBE3!important;font-size:.85rem;}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{color:#F7C873!important;font-size:.8rem;font-weight:700;letter-spacing:.12em;}
[data-testid="stSidebar"] [data-testid="stRadio"] label{border-radius:10px;padding:8px 12px;margin:2px 0;border-left:3px solid transparent;transition:background .2s ease,transform .2s ease;}
[data-testid="stSidebar"] [data-testid="stRadio"] label *{color:#F1F5FB!important;font-size:1rem;font-weight:500;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(255,255,255,.09);transform:translateX(3px);}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:rgba(245,166,35,.17);border-left-color:var(--amber);}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) *{color:#FFFFFF!important;font-weight:700;}
[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.22)!important;}
[data-testid="stSidebar"] .stButton>button{background:#FFFFFF;border:1px solid #FFFFFF;}
[data-testid="stSidebar"] .stButton>button *{color:var(--navy8)!important;font-weight:700;}
[data-testid="stSidebar"] .stButton>button:hover{background:#FEF3C7;border-color:var(--amber);}

/* ---------- Buttons ---------- */
.stApp .stButton>button,.stApp [data-testid="stFormSubmitButton"]>button{border-radius:11px;font-weight:600;min-height:2.7rem;
  background:#FFFFFF;border:1.5px solid var(--line-strong);transition:all .2s ease;}
.stApp .stButton>button *,.stApp [data-testid="stFormSubmitButton"]>button *{color:var(--navy8)!important;}
.stApp .stButton>button:hover,.stApp [data-testid="stFormSubmitButton"]>button:hover{border-color:var(--blue);background:#F1F5FC;transform:translateY(-1px);box-shadow:0 6px 16px rgba(36,86,166,.16);}
.stApp .stButton>button[kind="primary"],.stApp [data-testid="stBaseButton-primary"],.stApp [data-testid="stBaseButton-primaryFormSubmit"],.stApp [data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"]{
  background:linear-gradient(110deg,#173A6E,#2456A6);border:1.5px solid #173A6E;font-weight:700;box-shadow:0 6px 16px rgba(23,58,110,.28);}
.stApp .stButton>button[kind="primary"] *,.stApp [data-testid="stBaseButton-primary"] *,.stApp [data-testid="stBaseButton-primaryFormSubmit"] *,.stApp [data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] *{color:#FFFFFF!important;}
.stApp .stButton>button[kind="primary"]:hover,.stApp [data-testid="stBaseButton-primary"]:hover,.stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover{
  background:linear-gradient(110deg,#0F2548,#1B4585);border-color:var(--amber);box-shadow:0 10px 22px rgba(23,58,110,.36);}

/* ---------- Inputs ---------- */
[data-testid="stAppViewContainer"] .main input,[data-testid="stMain"] input,[data-testid="stAppViewContainer"] .main textarea,[data-testid="stMain"] textarea{color:var(--ink)!important;-webkit-text-fill-color:var(--ink)!important;font-size:1rem;}
[data-testid="stAppViewContainer"] .main [data-baseweb="select"] *,[data-testid="stMain"] [data-baseweb="select"] *{color:var(--ink)!important;}
[data-testid="stAppViewContainer"] .main [data-baseweb="input"],[data-testid="stMain"] [data-baseweb="input"],[data-testid="stAppViewContainer"] .main [data-baseweb="textarea"],[data-testid="stMain"] [data-baseweb="textarea"],[data-testid="stAppViewContainer"] .main [data-baseweb="select"]>div,[data-testid="stMain"] [data-baseweb="select"]>div{background:#FFFFFF!important;border-color:var(--line-strong)!important;border-radius:10px!important;}
[data-testid="stAppViewContainer"] .main [data-baseweb="input"]:focus-within,[data-testid="stMain"] [data-baseweb="input"]:focus-within,[data-testid="stAppViewContainer"] .main [data-baseweb="textarea"]:focus-within,[data-testid="stMain"] [data-baseweb="textarea"]:focus-within,[data-testid="stAppViewContainer"] .main [data-baseweb="select"]:focus-within>div,[data-testid="stMain"] [data-baseweb="select"]:focus-within>div{border-color:var(--blue)!important;box-shadow:0 0 0 3px rgba(36,86,166,.18)!important;}
[data-testid="stAppViewContainer"] .main input::placeholder,[data-testid="stMain"] input::placeholder,[data-testid="stAppViewContainer"] .main textarea::placeholder,[data-testid="stMain"] textarea::placeholder{color:#64748B!important;-webkit-text-fill-color:#64748B!important;opacity:1!important;}
[data-testid="stForm"]{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px 24px;box-shadow:0 2px 10px rgba(15,37,72,.05);}

/* ---------- Tabs / alerts / expanders / tables ---------- */
[data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);}
[data-baseweb="tab"] p{color:var(--ink2)!important;font-weight:600;font-size:1rem;}
[data-baseweb="tab"][aria-selected="true"] p{color:var(--navy8)!important;font-weight:800;}
[data-baseweb="tab"]:hover p{color:var(--blue)!important;}
[data-baseweb="tab-highlight"]{background:var(--amber)!important;height:3px!important;}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--line);}
[data-testid="stAlert"] *{color:var(--ink)!important;}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line);border-radius:14px;transition:border-color .2s ease,box-shadow .2s ease;}
[data-testid="stExpander"]:hover{border-color:#9DB2D3;box-shadow:0 8px 20px rgba(15,37,72,.08);}
[data-testid="stExpander"] summary{font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 2px 10px rgba(15,37,72,.05);}
hr{border-color:var(--line)!important;}

</style>
""", unsafe_allow_html=True)

# Searchable industrial-area directory covering major industrial clusters across India.
# Keep the original Bengaluru entries first so the demonstration records remain unchanged.
AREAS = [
    # Karnataka
    "Peenya Industrial Area", "Bommasandra Industrial Area", "Whitefield Industrial Area", "Bidadi Industrial Area",
    "Jigani Industrial Area, Bengaluru, Karnataka", "Dabaspet Industrial Area, Karnataka",
    "Harohalli Industrial Area, Karnataka", "Hoskote Industrial Area, Karnataka",
    "Mysuru Industrial Area, Karnataka", "Hubballi Industrial Area, Karnataka",
    "Belagavi Industrial Area, Karnataka", "Mangaluru Industrial Area, Karnataka",
    "Dharwad Industrial Area, Karnataka", "Tumakuru Industrial Area, Karnataka",
    # Tamil Nadu
    "Ambattur Industrial Estate, Chennai, Tamil Nadu", "Guindy Industrial Estate, Chennai, Tamil Nadu",
    "Sriperumbudur Industrial Park, Tamil Nadu", "Oragadam Industrial Area, Tamil Nadu",
    "Hosur Industrial Area, Tamil Nadu", "Coimbatore Industrial Estate, Tamil Nadu",
    "Tiruppur Industrial Area, Tamil Nadu", "Hosur SIPCOT, Tamil Nadu",
    # Maharashtra
    "Chakan MIDC, Pune, Maharashtra", "Bhosari MIDC, Pune, Maharashtra",
    "Talegaon MIDC, Pune, Maharashtra", "Ranjangaon MIDC, Maharashtra",
    "Taloja MIDC, Navi Mumbai, Maharashtra", "Tarapur MIDC, Maharashtra",
    "Nashik Ambad MIDC, Maharashtra", "Waluj MIDC, Chhatrapati Sambhajinagar, Maharashtra",
    "Butibori MIDC, Nagpur, Maharashtra",
    # Gujarat
    "Sanand Industrial Estate, Gujarat", "Vatva GIDC, Ahmedabad, Gujarat",
    "Changodar GIDC, Gujarat", "Ankleshwar GIDC, Gujarat", "Vapi GIDC, Gujarat",
    "Dahej Industrial Estate, Gujarat", "Hazira Industrial Area, Surat, Gujarat",
    "Makarpura GIDC, Vadodara, Gujarat",
    # Telangana and Andhra Pradesh
    "Jeedimetla Industrial Area, Hyderabad, Telangana", "Patancheru Industrial Area, Telangana",
    "Cherlapally Industrial Area, Hyderabad, Telangana", "Pashamylaram Industrial Area, Telangana",
    "Sri City Industrial Park, Andhra Pradesh", "Visakhapatnam Industrial Area, Andhra Pradesh",
    "Autonagar Industrial Estate, Vijayawada, Andhra Pradesh", "Kakinada Industrial Area, Andhra Pradesh",
    # Haryana, Uttar Pradesh and Rajasthan
    "IMT Manesar, Gurugram, Haryana", "Faridabad Industrial Area, Haryana",
    "Panipat Industrial Area, Haryana", "Noida Phase II Industrial Area, Uttar Pradesh",
    "Greater Noida Industrial Area, Uttar Pradesh", "Ghaziabad Industrial Area, Uttar Pradesh",
    "Kanpur Industrial Area, Uttar Pradesh", "Bhiwadi Industrial Area, Rajasthan",
    "Neemrana Industrial Area, Rajasthan", "Sitapura Industrial Area, Jaipur, Rajasthan",
    # Madhya Pradesh, Odisha, West Bengal and other regions
    "Pithampur Industrial Area, Madhya Pradesh", "Mandideep Industrial Area, Madhya Pradesh",
    "Kalinganagar Industrial Complex, Odisha", "Angul Industrial Area, Odisha",
    "Jharsuguda Industrial Area, Odisha", "Haldia Industrial Area, West Bengal",
    "Durgapur Industrial Area, West Bengal", "Howrah Industrial Area, West Bengal",
    "Baddi Industrial Area, Himachal Pradesh", "Ludhiana Focal Point, Punjab",
    "Rudrapur Industrial Area, Uttarakhand", "Kochi Industrial Area, Kerala",
    "Other / enter manually",
]
CATS={
"Wood residue":"wood_residue","Wood fibre / board input":"wood_fibre",
"Organic food waste":"organic_waste","Compost feedstock":"compost_feedstock",
"Textile offcuts":"textile_waste","Recycled textile fibre":"textile_fibre",
"Paper / cardboard waste":"paper_waste","Recycled paper fibre":"paper_fibre",
"Plastic scrap":"plastic_waste","Recycled plastic feedstock":"plastic_feedstock",
"Metal scrap":"metal_waste","Metal recycling feedstock":"metal_feedstock",
"Glass scrap":"glass_waste","Glass cullet":"glass_cullet",
"Reusable packaging":"packaging","Other / unclassified":"other"}
CAT_LABEL={v:k for k,v in CATS.items()}
COMPAT={"wood_residue":{"wood_fibre"},"organic_waste":{"compost_feedstock"},
"textile_waste":{"textile_fibre"},"paper_waste":{"paper_fibre"},
"plastic_waste":{"plastic_feedstock"},"metal_waste":{"metal_feedstock"},
"glass_waste":{"glass_cullet"},"packaging":{"packaging"},"other":{"other"}}
DIST={}
for a in AREAS:
    DIST[(a,a)]=2
for a,b,d in [(0,1,28),(0,2,24),(0,3,35),(1,2,32),(1,3,38),(2,3,45)]:
    DIST[(AREAS[a],AREAS[b])]=d; DIST[(AREAS[b],AREAS[a])]=d

def connect():
    c=sqlite3.connect(DB); c.execute("PRAGMA foreign_keys=ON"); return c

def seed(c):
    rows=[
    ("ABC Furniture","Furniture manufacturing",AREAS[0],"Supply","Sawdust and fine wood particles from furniture cutting","wood_residue",500,"kg/month",2,"Dry, untreated wood"),
    ("Green Packaging","Packaging",AREAS[0],"Demand","Clean dry wood fibre for board or packaging production","wood_fibre",300,"kg/month",4,"Clean and untreated"),
    ("Fresh Foods","Food processing",AREAS[1],"Supply","Vegetable peels and fruit pulp from food processing","organic_waste",700,"kg/month",.5,"Segregated organic material"),
    ("GreenGrow Compost","Compost production",AREAS[1],"Demand","Clean vegetable and fruit organic waste for composting","compost_feedstock",500,"kg/month",2,"No chemical contamination"),
    ("Textile Works","Textile manufacturing",AREAS[2],"Supply","Clean cotton fabric offcuts and textile scraps","textile_waste",350,"kg/month",1.5,"Cotton-rich segregated"),
    ("Eco Fibre Products","Recycled materials",AREAS[2],"Demand","Clean cotton fabric offcuts for recycled fibre recovery","textile_fibre",200,"kg/month",3,"Cotton-rich input"),
    ("PaperLoop Industries","Paper recycling",AREAS[0],"Supply","Cardboard and paper offcuts from packaging production","paper_waste",450,"kg/month",1,"Dry paper, no lamination"),
    ("BoardWorks","Board manufacturing",AREAS[0],"Demand","Recovered paper fibre for recycled board production","paper_fibre",400,"kg/month",2.5,"Clean paper fibre"),
    ("PolyCycle","Plastic recycling",AREAS[3],"Supply","Sorted rigid HDPE plastic manufacturing scrap","plastic_waste",250,"kg/month",3,"Sorted HDPE"),
    ("Moulded Products Co","Plastic products",AREAS[3],"Demand","Sorted HDPE scrap for recycled plastic feedstock","plastic_feedstock",180,"kg/month",5,"HDPE only")]
    for name,industry,loc,direction,desc,cat,qty,unit,price,quality in rows:
        cur=c.execute("INSERT INTO businesses(name,industry,location,created) VALUES(?,?,?,?)",(name,industry,loc,datetime.now().isoformat(timespec="seconds")))
        c.execute("INSERT INTO resources(business_id,direction,description,category,quantity,unit,price,quality) VALUES(?,?,?,?,?,?,?,?)",
        (cur.lastrowid,direction,desc,cat,qty,unit,price,quality))

def init():
    with connect() as c:
        c.execute("CREATE TABLE IF NOT EXISTS businesses(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT UNIQUE,industry TEXT,location TEXT,created TEXT)")
        c.execute("""CREATE TABLE IF NOT EXISTS resources(id INTEGER PRIMARY KEY AUTOINCREMENT,business_id INTEGER,direction TEXT,
        description TEXT,category TEXT,quantity REAL,unit TEXT,price REAL,quality TEXT,
        FOREIGN KEY(business_id) REFERENCES businesses(id) ON DELETE CASCADE)""")
        if c.execute("SELECT COUNT(*) FROM businesses").fetchone()[0]==0: seed(c)

def get_data():
    with connect() as c:
        b=pd.read_sql_query("SELECT * FROM businesses ORDER BY name",c)
        r=pd.read_sql_query("SELECT r.*,b.name business,b.industry,b.location FROM resources r JOIN businesses b ON b.id=r.business_id ORDER BY b.name",c)
    return b,r

def add_business(name,industry,area,resources):
    with connect() as c:
        cur=c.execute("INSERT INTO businesses(name,industry,location,created) VALUES(?,?,?,?)",(name.strip(),industry.strip(),area,datetime.now().isoformat()))
        for r in resources:
            c.execute("INSERT INTO resources(business_id,direction,description,category,quantity,unit,price,quality) VALUES(?,?,?,?,?,?,?,?)",
            (cur.lastrowid,*r))

def add_resource(bid,direction,desc,cat,qty,unit,price,quality):
    with connect() as c:
        c.execute("INSERT INTO resources(business_id,direction,description,category,quantity,unit,price,quality) VALUES(?,?,?,?,?,?,?,?)",
        (int(bid),direction,desc,cat,qty,unit,price,quality))

def remove_business(bid):
    with connect() as c:
        c.execute("DELETE FROM resources WHERE business_id=?",(int(bid),))
        c.execute("DELETE FROM businesses WHERE id=?",(int(bid),))

def reset_demo():
    with connect() as c:
        c.execute("DELETE FROM resources"); c.execute("DELETE FROM businesses"); seed(c)

def base_qty(q,u):
    return (q*1000,"kg/month") if u.startswith("tonnes") else (q,u)

def sim_text(a,b):
    try:
        m=TfidfVectorizer(ngram_range=(1,2),stop_words="english").fit_transform([str(a),str(b)])
        return float(cosine_similarity(m[0:1],m[1:2])[0,0])
    except ValueError: return 0.0

def discover(resources,max_km=50,threshold=25):
    supplies=resources[resources.direction=="Supply"]; demands=resources[resources.direction=="Demand"]; out=[]
    for _,s in supplies.iterrows():
        for _,d in demands.iterrows():
            if s.business_id==d.business_id or d.category not in COMPAT.get(s.category,{s.category}): continue
            sq,su=base_qty(float(s.quantity),s.unit); dq,du=base_qty(float(d.quantity),d.unit)
            if su!=du: continue
            # Distances are illustrative for the four demo Bengaluru areas; other area pairs use a fallback estimate.
            km=DIST.get((s.location,d.location),50)
            if km>max_km: continue
            text=sim_text(s.description,d.description); coverage=min(sq,dq)/dq if dq else 0
            distance_score=max(0,100*(1-km/max(max_km,1)))
            price_ok=float(d.price)<=0 or float(s.price)<=float(d.price)
            score=min(100,max(0,50+20*text*100+20*coverage*100+10*distance_score+(5 if price_ok else -10)))
            if score>=threshold:
                out.append({"supply_id":int(s.id),"demand_id":int(d.id),"Supplier":s.business,"Buyer":d.business,
                "Material":CAT_LABEL.get(s.category,s.category),"Offer":s.description,"Need":d.description,
                "Available":sq,"Demand":dq,"Potential quantity":min(sq,dq),"Unit":su,"Distance (km)":km,
                "Text similarity (%)":round(text*100,1),"Score":round(score,1),"Price check":"Within limit" if price_ok else "Review price",
                "Supplier quality":s.quality,"Buyer quality":d.quality,
                "Reason":f"Material category is permitted by the demo knowledge base. Description similarity is {text*100:.0f}%; potential quantity covers {coverage*100:.0f}% of demand; estimated distance is {km} km."})
    return pd.DataFrame(out).sort_values("Score",ascending=False).reset_index(drop=True) if out else pd.DataFrame()

def allocate(m):
    if m.empty:return pd.DataFrame()
    m=m.reset_index(drop=True); n=len(m); c=-(m["Score"].to_numpy()/100)
    A=[]; rhs=[]
    for col,cap in [("supply_id","Available"),("demand_id","Demand")]:
        for key,g in m.groupby(col):
            row=[0.0]*n
            for i in g.index: row[i]=1.0
            A.append(row); rhs.append(float(g.iloc[0][cap]))
    bounds=[(0,float(x)) for x in m["Potential quantity"]]
    res=linprog(c,A_ub=A,b_ub=rhs,bounds=bounds,method="highs")
    if res.success:
        m["Allocated quantity"]=res.x
        return m[m["Allocated quantity"]>1e-6].copy()
    return pd.DataFrame()

def make_graph(m):
    g=nx.DiGraph()
    for _,r in m.iterrows():g.add_edge(r.Supplier,r.Buyer,score=r.Score,material=r.Material)
    return g

def chains(g):
    out=[]
    for s in g.nodes:
        for t in g.nodes:
            if s!=t:
                for p in nx.all_simple_paths(g,s,t,cutoff=3):
                    if len(p)>=3:out.append(p)
    return out

def hero(k,t,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{k}</div><h1>{t}</h1><p>{desc}</p></div>',unsafe_allow_html=True)
def metric(col,label,value,note):
    col.markdown(f'<div class="metric"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>',unsafe_allow_html=True)
def section(t,s=""):
    st.markdown(f'<div class="section-title">{t}</div><div class="section-sub">{s}</div>',unsafe_allow_html=True)

init()
businesses,resources=get_data()
with st.sidebar:
    st.markdown("## ♻️ SymbioLink")
    st.caption("INDUSTRIAL RESOURCE INTELLIGENCE")
    page=st.radio("WORKSPACE",["Overview","Business & Resources","AI Discovery","Network Explorer","Scenario Lab"])
    st.divider()
    st.markdown(f"🏭 **{len(businesses)}** businesses")
    st.markdown(f"♻️ **{len(resources)}** resource records")
    st.caption("Local SQLite database")
    if st.button("↻ Restore demo data",use_container_width=True):
        reset_demo(); st.session_state.pop("matches",None); st.rerun()

if page=="Overview":
    hero("INDUSTRIAL SYMBIOSIS · RESOURCE EXCHANGE INTELLIGENCE","Turn by-products into business opportunities.","Discover potential material exchanges, evaluate feasibility and explore connected business ecosystems.")
    matches=st.session_state.get("matches",pd.DataFrame())
    cols=st.columns(4)
    metric(cols[0],"REGISTERED BUSINESSES",len(businesses),"Participating organizations")
    metric(cols[1],"RESOURCE RECORDS",len(resources),"Supply and demand entries")
    metric(cols[2],"TOTAL LISTED SUPPLY",f"{resources[resources.direction=='Supply'].quantity.sum():,.0f}","Listed quantity · mixed units")
    metric(cols[3],"CANDIDATE CONNECTIONS",len(matches),"Run discovery to refresh")
    st.write("")
    left,right=st.columns([1.3,1])
    with left:
        section("How the lab works","From business data to potential resource-exchange networks.")
        st.markdown("""<div class="panel">
        <p>🟢 <b>01 · Capture resources</b><br><span class="muted">Businesses list available by-products and required inputs.</span></p><hr>
        <p>🧠 <b>02 · Understand and compare</b><br><span class="muted">Text similarity and material rules identify candidate pathways.</span></p><hr>
        <p>⚖️ <b>03 · Evaluate feasibility</b><br><span class="muted">Quantity, unit, distance and price constraints are checked.</span></p><hr>
        <p>🔗 <b>04 · Optimize and simulate</b><br><span class="muted">Allocation and scenario tools explore alternatives.</span></p></div>""",unsafe_allow_html=True)
    with right:
        section("Resource portfolio","Supply versus demand records.")
        counts=resources.groupby("direction").size().reindex(["Supply","Demand"],fill_value=0)
        fig=go.Figure(go.Pie(labels=counts.index,values=counts.values,hole=.68,marker=dict(colors=["#173A6E","#F5A623"],line=dict(color="white",width=3)),textinfo="label+value",textfont=dict(size=14,color="#0F172A")))
        fig.update_layout(height=250,margin=dict(l=0,r=0,t=8,b=0),showlegend=False,paper_bgcolor="rgba(0,0,0,0)",font=dict(family="Inter, Segoe UI, Arial, sans-serif",size=14,color="#0F172A"))
        st.plotly_chart(fig,use_container_width=True)
    section("Business directory","Registered organizations in the local database.")
    st.dataframe(businesses[["name","industry","location"]].rename(columns={"name":"Business","industry":"Industry","location":"Industrial area"}),use_container_width=True,hide_index=True)
    st.info("The demonstration data is fictional. Candidate exchanges require material, safety and regulatory validation.")

elif page=="Business & Resources":
    hero("DATA MANAGEMENT","Business & resource registry","Register companies and maintain multiple supply and demand records for each organization.")
    t1,t2=st.tabs(["＋ Register business","Manage records"])
    with t1:
        with st.form("new_business",clear_on_submit=True):
            st.subheader("Business profile")
            a,b=st.columns(2); name=a.text_input("Business name *"); industry=b.text_input("Industry *")
            c,d=st.columns(2)
            area=c.selectbox("Industrial area",AREAS,help="Type in this searchable list to find industrial areas across India.")
            contact=d.text_input("Contact / reference (optional)")
            manual_area=st.text_input("Or enter ANY industrial area manually (optional)",placeholder="e.g. Chakan MIDC, Pune, Maharashtra",help="You are not limited to the suggested locations. If you type a location here, it will be saved instead of the dropdown selection.")
            st.divider(); st.subheader("Resource the business can supply")
            a,b=st.columns(2); offer=a.text_input("Supply description *"); offer_cat=a.selectbox("Supply category",list(CATS))
            offer_qty=b.number_input("Available quantity",min_value=0.0,value=100.0); offer_unit=b.selectbox("Supply unit",["kg/month","tonnes/month","litres/month","units/month"])
            offer_price=b.number_input("Asking price per unit (₹)",min_value=0.0,value=0.0); offer_quality=st.text_input("Supply quality / condition")
            st.divider(); st.subheader("Resource the business requires (optional)")
            a,b=st.columns(2); need=a.text_input("Required material description"); need_cat=a.selectbox("Required category",list(CATS),key="needcat")
            need_qty=b.number_input("Required quantity",min_value=0.0,value=0.0); need_unit=b.selectbox("Required unit",["kg/month","tonnes/month","litres/month","units/month"])
            max_price=b.number_input("Maximum acceptable price per unit (₹)",min_value=0.0,value=0.0); need_quality=st.text_input("Required quality / specification")
            save=st.form_submit_button("Save business profile",type="primary",use_container_width=True)
            if save:
                if not name.strip() or not industry.strip() or not offer.strip():st.error("Business name, industry and supply description are required.")
                elif area == "Other / enter manually" and not manual_area.strip():st.error("Please enter your industrial area, city and state in the manual field.")
                elif name.strip().lower() in businesses.name.str.lower().values:st.error("A business with this name already exists.")
                else:
                    # Any manually typed location takes priority, even if it is not in the dropdown.
                    selected_area=manual_area.strip() if manual_area.strip() else area
                    rec=[("Supply",offer,CATS[offer_cat],offer_qty,offer_unit,offer_price,offer_quality)]
                    if need.strip() and need_qty>0:rec.append(("Demand",need,CATS[need_cat],need_qty,need_unit,max_price,need_quality))
                    add_business(name,industry,selected_area,rec);st.success("Business saved.");st.rerun()
    with t2:
        if not businesses.empty:
            with st.form("extra_resource"):
                chosen=st.selectbox("Business",businesses.name.tolist()); direction=st.selectbox("Record type",["Supply","Demand"])
                desc=st.text_input("Material description"); cat=st.selectbox("Material category",list(CATS),key="extra_cat")
                qty=st.number_input("Quantity",min_value=0.0,value=100.0); unit=st.selectbox("Unit",["kg/month","tonnes/month","litres/month","units/month"],key="extra_unit")
                price=st.number_input("Price / maximum acceptable price per unit (₹)",min_value=0.0,value=0.0); quality=st.text_input("Quality / specification")
                add=st.form_submit_button("Add resource",type="primary")
                if add:
                    if not desc.strip() or qty<=0:st.error("Enter a description and positive quantity.")
                    else:
                        add_resource(businesses.loc[businesses.name==chosen,"id"].iloc[0],direction,desc,CATS[cat],qty,unit,price,quality);st.success("Resource added.");st.rerun()
        section("Current resource records")
        st.dataframe(resources[["business","direction","description","category","quantity","unit","price"]].rename(columns={"business":"Business","direction":"Type","description":"Material","category":"Category","quantity":"Quantity","unit":"Unit","price":"Price ₹"}),use_container_width=True,hide_index=True)
        if not businesses.empty:
            with st.form("delete_business"):
                delname=st.selectbox("Business to delete",businesses.name.tolist()); confirm=st.checkbox("I understand its resource records will also be deleted.")
                delete=st.form_submit_button("Delete business")
                if delete:
                    if not confirm:st.error("Please confirm deletion.")
                    else:remove_business(businesses.loc[businesses.name==delname,"id"].iloc[0]);st.session_state.pop("matches",None);st.rerun()

elif page=="AI Discovery":
    hero("AI MATCHING ENGINE","Discover hidden resource connections","Identify candidate supplier–buyer pathways using material rules, NLP similarity and business constraints.")
    resources=get_data()[1]
    a,b,c=st.columns(3); threshold=a.slider("Minimum compatibility score",0,100,45); maxkm=b.slider("Maximum distance (km)",1,100,50)
    run=c.button("✦ Run AI discovery",type="primary",use_container_width=True)
    if run:
        st.session_state.matches=discover(resources,maxkm,threshold)
        st.session_state.allocations=allocate(st.session_state.matches)
    m=st.session_state.get("matches",pd.DataFrame())
    if run or not m.empty:
        if m.empty:st.warning("No candidate exchanges found. Check resource categories or widen the distance limit.")
        else:
            alloc=st.session_state.get("allocations",pd.DataFrame())
            x,y,z=st.columns(3)
            metric(x,"CANDIDATE LINKS",len(m),"Before allocation")
            metric(y,"ALLOCATED LINKS",len(alloc),"Positive optimized quantities")
            metric(z,"ALLOCATED QUANTITY",f"{alloc['Allocated quantity'].sum():,.1f}" if not alloc.empty else "0","Base units · compatible records")
            section("Ranked candidate pathways","Scores are decision-support indicators, not certified material-suitability ratings.")
            st.dataframe(m[["Supplier","Buyer","Material","Potential quantity","Unit","Distance (km)","Text similarity (%)","Score","Price check"]],use_container_width=True,hide_index=True)
            st.subheader("Recommendation explanation")
            idx=st.selectbox("Select a candidate",range(len(m)),format_func=lambda i:f"{m.iloc[i].Supplier} → {m.iloc[i].Buyer} · {m.iloc[i].Score}/100")
            r=m.iloc[idx]
            st.markdown(f'<div class="panel"><b>{r.Supplier} → {r.Buyer}</b><p class="muted">{r.Reason}</p><span class="small-muted">Supply condition: {r["Supplier quality"] or "Not specified"} · Buyer requirement: {r["Buyer quality"] or "Not specified"} · Price: {r["Price check"]}</span></div>',unsafe_allow_html=True)
            st.subheader("Optimized resource allocation")
            if not alloc.empty:
                view=alloc[["Supplier","Buyer","Material","Allocated quantity","Unit","Score","Distance (km)"]]
                st.dataframe(view,use_container_width=True,hide_index=True)
                st.download_button("⬇ Download allocation CSV",view.to_csv(index=False).encode(), "symbiolink_allocations.csv","text/csv")
            st.caption("SciPy linear programming maximizes score-weighted allocated quantity while respecting each supply and demand record capacity.")
    else:st.markdown('<div class="panel"><b>Discovery engine ready</b><p class="muted">Run discovery to compare supply and demand records. The engine applies material-category rules, TF-IDF similarity, quantity coverage, distance and price checks.</p></div>',unsafe_allow_html=True)

elif page=="Network Explorer":
    hero("GRAPH INTELLIGENCE","Explore the business ecosystem","Visualize candidate exchanges and identify potential multi-company resource chains.")
    m=st.session_state.get("matches",pd.DataFrame())
    if m.empty:st.info("Run AI Discovery first.")
    else:
        g=make_graph(m);pos=nx.spring_layout(g,seed=21,k=1.2)
        ex=[];ey=[]
        for u,v in g.edges:
            ex += [pos[u][0],pos[v][0],None];ey += [pos[u][1],pos[v][1],None]
        edges=go.Scatter(x=ex,y=ey,mode="lines",line=dict(width=2.5,color="#64748B"),hoverinfo="none")
        nxv=[];nyv=[];labels=[];hover=[]
        for n in g.nodes:
            nxv.append(pos[n][0]);nyv.append(pos[n][1]);labels.append(n);hover.append(f"{n}<br>{g.degree(n)} candidate links")
        nodes=go.Scatter(x=nxv,y=nyv,mode="markers+text",text=labels,textposition="bottom center",textfont=dict(size=13,color="#0F172A"),hovertext=hover,hoverinfo="text",marker=dict(size=30,color="#173A6E",line=dict(width=3,color="#F5A623")))
        fig=go.Figure([edges,nodes]);fig.update_layout(height=590,showlegend=False,margin=dict(l=10,r=10,t=10,b=30),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis=dict(visible=False),yaxis=dict(visible=False))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Directed links represent candidate supplier → buyer pathways. The graph layout is not a geographic map.")
        paths=chains(g);section("Potential multi-company chains",f"{len(paths)} paths with at least three businesses.")
        if paths:
            for p in paths[:15]:st.write(" → ".join(p))
        else:st.info("No multi-company chain is present yet. Add businesses that both consume one material and supply another.")

elif page=="Scenario Lab":
    hero("WHAT-IF ANALYSIS","Stress-test a resource exchange","Change supply, demand and transport assumptions and compare the resulting allocation.")
    m=st.session_state.get("matches",pd.DataFrame())
    if m.empty:st.info("Run AI Discovery first, then return here.")
    else:
        a,b=st.columns(2);supplier=a.selectbox("Supplier to change",sorted(m.Supplier.unique()));buyer=b.selectbox("Buyer to change",sorted(m.Buyer.unique()))
        supply_pct=st.slider("Supplier availability",0,150,100,5);demand_pct=st.slider("Buyer demand",50,200,100,5);freight=st.slider("Transport cost multiplier",50,250,100,10)
        if st.button("▶ Run scenario",type="primary"):
            sim=m.copy();sim.loc[sim.Supplier==supplier,"Available"]*=supply_pct/100;sim.loc[sim.Buyer==buyer,"Demand"]*=demand_pct/100
            sim["Potential quantity"]=sim[["Available","Demand"]].min(axis=1);sim["Score"]=(sim.Score-(freight-100)*.08).clip(0,100)
            new=allocate(sim);old=allocate(m);oldq=old["Allocated quantity"].sum() if not old.empty else 0;newq=new["Allocated quantity"].sum() if not new.empty else 0
            x,y,z=st.columns(3);metric(x,"BASELINE ALLOCATION",f"{oldq:,.1f}","Original network");metric(y,"SCENARIO ALLOCATION",f"{newq:,.1f}","After changes");metric(z,"CHANGE",f"{newq-oldq:+,.1f}","Base units")
            if not new.empty:st.dataframe(new[["Supplier","Buyer","Allocated quantity","Unit","Score"]],use_container_width=True,hide_index=True)
            st.caption("Transport multiplier adjusts ranking score as a scenario assumption; it is not an actual freight quotation.")

st.markdown("<div class='footer'>SYMBIOLINK · INDUSTRIAL SYMBIOSIS DISCOVERY LAB · STUDENT PROJECT PROTOTYPE</div>",unsafe_allow_html=True)
