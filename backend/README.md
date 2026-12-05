# ObjectLens (Flutter + Python)

## Backend
cd backend
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
Open http://localhost:8000/docs to test.

## Flutter app
1. flutter create .   (inside flutter_app, generates android/ios folders; keeps lib/ and pubspec.yaml)
2. flutter pub get
3. Edit baseUrl in lib/api_service.dart
4. Android: android/app/src/main/AndroidManifest.xml
     <uses-permission android:name="android.permission.CAMERA"/>
     <uses-permission android:name="android.permission.INTERNET"/>
     and on <application ...> add: android:usesCleartextTraffic="true"
   android/app/build.gradle -> minSdkVersion 21 (or higher)
   iOS: ios/Runner/Info.plist -> NSCameraUsageDescription
5. flutter run

## Website login (staff / student)

The website at `/web/` now requires a login (`/web/login.html`). Accounts live in the
MongoDB `users` collection.

| Role | Can do |
|------|--------|
| staff | add / delete students, create and delete logins |
| student | see own profile and own attendance |

Environment variables (set them on Render / in your shell):

| Variable | Meaning |
|----------|---------|
| `JWT_SECRET` | long random string used to sign login tokens (**required in production**) |
| `STAFF_ROLL_NUMBER` / `STAFF_PASSWORD` | first staff account, created automatically when no staff exists (default `ADMIN` / `admin123`, change it!) |

Students can create their own login on the login page ("Create account") once staff have
registered their roll number; staff can also create logins from the dashboard.

**Single `users` collection:** staff and students are both stored in the MongoDB `users`
collection (`role: "staff"` or `"student"`). A student's login is just a password added to
their own student document. Students saved earlier in the old `students` collection are copied
into `users` automatically at startup; after checking the data you can drop the old collection.
