\# CampusSafetyAI – AI-Powered Campus Safety Monitoring System



\## Overview



CampusSafetyAI is an AI-powered campus safety monitoring system designed to improve security through real-time video analysis, automated incident detection and dashboard-based monitoring.



The system uses computer vision and deep learning models to identify potential safety threats through a webcam or video input. It provides a centralized monitoring dashboard and supports email notifications for security-related incidents.



\## Key Features



\- \*\*Person Detection and Counting:\*\* Detects people in the camera feed and monitors occupancy.

\- \*\*Restricted Area Monitoring:\*\* Identifies unauthorized entry into predefined restricted zones.

\- \*\*Fire and Smoke Detection:\*\* Detects potential fire and smoke events using a custom-trained YOLO model.

\- \*\*Crowd Detection:\*\* Monitors crowd activity and identifies potential overcrowding.

\- \*\*Violence Detection:\*\* Uses an X3D deep learning model to identify potentially violent activities.

\- \*\*ID Card Detection:\*\* Detects ID cards using a custom-trained object detection model.

\- \*\*Real-Time Dashboard:\*\* Displays monitoring information through a web-based dashboard.

\- \*\*Email Notifications:\*\* Sends incident notifications to configured security and administration email addresses.

\- \*\*Incident Monitoring:\*\* Supports incident records and evidence management.



\## Technologies Used



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Computer Vision | OpenCV |

| Object Detection | YOLO |

| Deep Learning | PyTorch |

| Violence Detection | X3D |

| Web Framework | Flask |

| Frontend | HTML, CSS, JavaScript |

| Notifications | SMTP / Gmail |

| Version Control | Git and GitHub |



\## AI Models



The project uses the following models:



| Model File | Purpose |

|---|---|

| `yolo11n.pt` | Person detection |

| `fire\_smoke\_best.pt` | Fire and smoke detection |

| `id\_card\_best.pt` | ID card detection |

| `yolo11n-pose.pt` | Human pose estimation |

| `x3d\_m\_rwf2000\_best.pth` | Violence detection |



\## Project Structure



```text

CampusSafetyAI/

│

├── alerts/

│

├── models/

│   ├── yolo11n.pt

│   ├── fire\_smoke\_best.pt

│   ├── id\_card\_best.pt

│   ├── yolo11n-pose.pt

│   └── x3d\_m\_rwf2000\_best.pth

│

├── src/

│

├── static/

│

├── templates/

│

├── app.py

├── campus\_safety\_demo.py

├── campus\_safety\_demo1.py

├── alert\_engine.py

├── notification\_service.py

├── explainable\_ai.py

├── main\_pipeline.py

│

├── .env.example

├── .gitignore

└── README.md

```



\## Installation and Setup



\### 1. Clone the Repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

```



\### 2. Navigate to the Project Directory



```bash

cd CampusSafetyAI

```



\### 3. Create a Virtual Environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 4. Install Dependencies



Install the Python dependencies required by the project.



A `requirements.txt` file will be provided with the project's verified dependencies.



\### 5. Configure Email Notifications



Create a `.env` file using `.env.example` as a reference.



Configure the required environment variables:



```env

SMTP\_USERNAME=your\_email@gmail.com

SMTP\_PASSWORD=your\_gmail\_app\_password

SECURITY\_EMAIL=security\_email@example.com

ADMIN\_EMAIL=admin\_email@example.com

```



Use a Gmail App Password where required. Never upload your actual `.env` file or credentials to GitHub.



\## Running the Project



\### Start the Web Dashboard



```bash

python app.py

```



\### Start the AI Monitoring System



The primary monitoring script supports webcam input.



```bash

python campus\_safety\_demo1.py --source 0

```



The webcam index `0` refers to the default computer webcam.



Check the script's available command-line options if your configuration requires additional arguments.



\## Model Evaluation



The violence detection model was evaluated using the RWF-2000 dataset.



Previously recorded evaluation results:



| Metric | Result |

|---|---:|

| Accuracy | 82.00% |

| Precision | 91.03% |

| Recall | 71.00% |

| F1-Score | 79.78% |



These results represent the recorded evaluation on 400 video clips and should not be interpreted as guaranteed real-world detection performance.



\## Security and Privacy



\- Keep Gmail credentials and other secrets in `.env`.

\- Do not upload private incident evidence or personal identification images.

\- Do not expose sensitive campus monitoring data publicly.

\- Use authorized camera feeds and obtain appropriate permissions before deployment.



\## Project Status



CampusSafetyAI is a prototype developed for academic and research purposes.



The system integrates multiple AI-based safety monitoring modules with a web dashboard and incident notification functionality.



Individual modules should be validated under the intended deployment conditions before production use.



\## Future Enhancements



\- Improve detection accuracy under challenging lighting conditions.

\- Optimize real-time processing performance.

\- Enhance ID card recognition.

\- Improve incident classification and explainability.

\- Expand dashboard analytics and reporting.

\- Evaluate performance in real campus environments.



\## Author



Developed as an academic project focused on AI-powered campus safety, computer vision and intelligent surveillance.



\## License



A license can be added after deciding the intended usage and distribution permissions for the project and its included model weights.

