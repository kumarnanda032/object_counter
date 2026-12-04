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
