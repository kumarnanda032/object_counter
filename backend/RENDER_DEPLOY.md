# Deploy on Render (Docker)

1. Push this backend folder to a GitHub repo (main.py, requirements.txt, Dockerfile at the repo root).
2. Render dashboard -> New + -> Web Service -> connect the repo.
3. Language: Docker. Instance type: Free (or a paid one with more RAM).
4. Create Web Service, wait for the build, then open https://<name>.onrender.com/docs
5. In Flutter set: const String baseUrl = 'https://<name>.onrender.com';
