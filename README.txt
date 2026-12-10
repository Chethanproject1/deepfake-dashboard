DEEPFAKE DETECTION STREAMLIT DASHBOARD

FILES
- app.py: Streamlit dashboard
- requirements.txt: Python packages
- deepfake_dashboard_demo_dataset (1).csv: Your dataset

RUN LOCALLY
1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Run: py -m venv .venv
4. Activate: .venv\Scripts\activate
5. Run: pip install -r requirements.txt
6. Run: streamlit run app.py
7. Your browser should open the dashboard.

DEPLOY TO STREAMLIT COMMUNITY CLOUD
1. Create/sign in to GitHub.
2. Create a new public repository.
3. Upload app.py, requirements.txt and the CSV file.
4. Open https://share.streamlit.io/
5. Sign in with GitHub and click Create app.
6. Select your repository, branch (usually main), and main file path (app.py).
7. Click Deploy.

IMPORTANT
The CSV must be in the same GitHub repository as app.py if you want the app to load it automatically. Alternatively, visitors can upload a CSV using the sidebar uploader.
