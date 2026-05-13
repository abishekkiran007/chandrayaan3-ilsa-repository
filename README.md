#  Chandrayaan-3 — ILSA Data Repository

An educational repository for exploring and analyzing **ILSA (Instrument for Lunar Seismic Activity)** data from ISRO's historic **Chandrayaan-3** mission.

---

##  About Chandrayaan-3

Chandrayaan-3 is India's third lunar exploration mission, launched on **July 14, 2023**, successfully landing on the **lunar south pole on August 23, 2023** — making India the first country to achieve a soft landing at the Moon's south pole.

---

##  About ILSA

**ILSA (Instrument for Lunar Seismic Activity)** is a micro-electro-mechanical system (MEMS)-based seismometer mounted on the Vikram Lander.

-  **First seismometer ever deployed on the Moon's south pole**
-  Measures ground vibrations caused by natural moonquakes, meteorite impacts, and artificial events
-  On **August 26, 2023**, ILSA recorded a natural moonquake-like event
-  Sensitivity: detects vibrations as small as a few nanometres

---

##  Repository Structure

```
chandrayaan3-ilsa-repository/
│
├── data/
│   └── ILSA/             
│
├── scripts/
│   ├── load_data.py        
│   ├── ilsa_analysis.py    
│   └── utils.py            
│
├── outputs/                
├── docs/                   
├── requirements.txt       
└── README.md
```

---

##  Getting Started

### 1. Cloning the Repository
```bash
git clone [https://github.com/abishekkiran007/chandrayaan3-ilsa-repository.git]
cd chandrayaan3-ilsa-repository
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Adding ILSA Data
- Download ILSA data from [ISSDC ISRO Data Repository](https://www.issdc.gov.in/isda.html)
- Place the downloaded files inside `data/ILSA/`

### 4. Run the Analysis
```bash
python scripts/ilsa_analysis.py
```

This will automatically generate and save the following plots in `outputs/ILSA/`:
| Plot | Description |
|---|---|
| `ilsa_waveform.png` | Raw & normalized seismic waveform |
| `ilsa_spectrogram.png` | Time-frequency spectrogram |
| `ilsa_event_detection.png` | Detected seismic events highlighted |

---

##  Data Source

All data is sourced from the **ISSDC (Indian Space Science Data Centre)** — ISRO's official data repository.

https://www.issdc.gov.in/isda.html

---

##  Technologies Used

- **Python 3.x**
- **Pandas** — Data loading & manipulation
- **NumPy** — Numerical computation
- **Matplotlib** — Visualization
- **SciPy** — Signal processing & filtering
- **Astropy** — FITS file support

---

##  Sample Outputs

Running `ilsa_analysis.py` produces:

1. **Seismic Waveform** — Raw and normalized amplitude vs time
2. **Spectrogram** — Frequency content of the seismic signal over time
3. **Event Detection** — Automatically highlights moonquake events using threshold-based detection

---

##  Educational Purpose

This repository is created as part of a **MacroEdtech** educational project to help students explore real ISRO space mission data and learn scientific data analysis using Python.

---

##  Author

**Abishek Devanand**
- GitHub: -[@abishekkiran007](https://github.com/abishekkiran007)
- Email: abishek07d@gmail.com

---

##  License

This project is open-source and available under the [MIT License](LICENSE).

---

> *"The Moon is the first milestone on the road to the stars."* — Arthur C. Clarke
