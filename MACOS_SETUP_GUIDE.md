# Satyabama App: macOS Setup Guide

This guide will help you run the **Smart Indian Farmer Assistant (Satyabama)** on your macOS machine. 

To avoid conflicts with your other project (`specialx`) and the macOS "AirPlay Receiver", we have configured custom ports:
- **Frontend:** [http://localhost:3005](http://localhost:3005)
- **Backend:** [http://localhost:5005](http://localhost:5005)

---

## 🛠️ Prerequisites

1. **Docker Desktop for Mac**: [Download and Install](https://www.docker.com/products/docker-desktop/)
2. **Node.js** (Optional, for local dev): `brew install node`
3. **Python 3.10+** (Optional, for local ML dev): `brew install python`

---

## 🚀 Option 1: Run with Docker (Recommended)

This is the easiest way to run the entire ecosystem (MongoDB, Backend, Frontend, and 3 ML Services).

1. **Start the app**:
   ```bash
   docker-compose up --build
   ```
2. **Access the App**: Click [http://localhost:3005](http://localhost:3005) in your browser.

---

## 🛠️ Option 2: Manual Local Setup

If you prefer to run services individually for development.

### 1. Backend
```bash
cd backend
npm install
npm start
```
Note: Ensure you update `backend/.env` if you want to change the port from its default `5001`.

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
The frontend will pick up the custom API URL from `.env`.

### 3. ML Services
For each service in `ml_services/`:
```bash
cd ml_services/[service_name]
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

---

## 🔍 Troubleshooting

### Port Conflict with AirPlay
If you see an error about port `5000` being in use, even though we moved to `5005`, it might be because some internal service still tries to bind to it. 
To disable AirPlay Receiver:
- **System Settings** > **General** > **AirPlay & Handoff** > Toggle **AirPlay Receiver** to **OFF**.

### MongoDB Connection
Docker handles MongoDB automatically. If running manually, ensure you have MongoDB running locally on port `27017`.
