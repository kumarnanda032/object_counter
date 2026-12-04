# MongoDB setup (student data + profile pics)

1. MongoDB Atlas -> create free M0 cluster.
2. Database Access -> Add user (username + password).
3. Network Access -> Add IP -> 0.0.0.0/0 (needed for Render).
4. Connect -> Drivers -> copy the connection string:
   mongodb+srv://<user>:<password>@cluster0.xxxxx.mongodb.net/
   (URL-encode special characters in the password, e.g. @ -> %40)

## Run locally
Windows : set MONGODB_URI=mongodb+srv://...
Mac/Linux: export MONGODB_URI="mongodb+srv://..."
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
Open http://localhost:8000/web/

## Render
Service -> Environment -> Add variable: MONGODB_URI = your connection string
Push the updated files to GitHub; Render redeploys automatically.
Open https://<your-service>.onrender.com/web/
