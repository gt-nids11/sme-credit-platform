import React, { useState } from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import axios from 'axios';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

function App() {
  const [businessId, setBusinessId] = useState('SME-12345');
  const [assessment, setAssessment] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const performAssessment = async () => {
    setLoading(true);
    setError(null);
    try {
      // Mock Data Pipeline JSON
      const requestPayload = {
        business_id: businessId,
        monthly_revenues: [12000, 15000, 14000, 16000, 18000, 15000, 20000, 21000, 23000, 22000, 25000, 26000],
        txn_count: 320,
        avg_payment_delay_days: 12.5,
        gst_filed: true,
        supplier_payments_ontime_pct: 85.0
      };

      // Mock Token retrieval via OAuth API
      const tokenRes = await axios.post('http://localhost:8000/api/v1/auth/token');
      const token = tokenRes.data.access_token;

      // Executing Model Prediction (Pandas, XGBoost, Neo4j, Blockchain concepts behind REST)
      const res = await axios.post('http://localhost:8000/api/v1/sme/assess', requestPayload, {
        headers: {
          'Authorization': `Bearer ${token}`
        }
      });
      
      setAssessment(res.data);
    } catch (err) {
      console.error(err);
      setError('Failed to reach ML pipeline. Ensure the backend and infrastructure (Redis, PG) are running.');
    } finally {
      setLoading(false);
    }
  };

  const getChartData = () => {
    if (!assessment || !assessment.shap_explanations) return null;
    
    return {
      labels: assessment.shap_explanations.map(exp => exp[0]),
      datasets: [
        {
          label: 'SHAP Value Impact',
          data: assessment.shap_explanations.map(exp => exp[1]),
          backgroundColor: 'rgba(59, 130, 246, 0.8)', // Tailwind sme-primary
        }
      ]
    };
  };

  return (
    <div className="min-h-screen bg-sme-dark text-slate-200 font-sans p-8">
      <div className="max-w-5xl mx-auto space-y-6">
        
        <header className="flex justify-between items-center border-b border-slate-700 pb-4">
          <h1 className="text-3xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-emerald-400">
            Enterprise SME Credit Assessment
          </h1>
          <div className="text-sm font-light text-slate-400">
            Powered by FastAPI, XGBoost, Neo4j, & Hyperledger
          </div>
        </header>

        <section className="bg-slate-800 rounded-xl p-6 shadow-xl border border-slate-700">
          <div className="flex gap-4">
            <input 
              type="text" 
              value={businessId}
              onChange={(e) => setBusinessId(e.target.value)}
              className="px-4 py-2 bg-slate-900 border border-slate-700 rounded-lg outline-none focus:border-blue-500 w-64"
              placeholder="Enter Business ID"
            />
            <button 
              onClick={performAssessment}
              disabled={loading}
              className="px-6 py-2 bg-blue-600 hover:bg-blue-500 active:bg-blue-700 text-white font-medium rounded-lg transition-colors flex items-center justify-center min-w-[160px]"
            >
              {loading ? (
                <span className="animate-pulse">Processing...</span>
              ) : (
                "Run ML Assessment"
              )}
            </button>
          </div>
          {error && <p className="text-red-400 mt-4 text-sm">{error}</p>}
        </section>

        {assessment && (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col items-center justify-center">
              <div className="text-sm text-slate-400 uppercase tracking-widest mb-2">Credit Score</div>
              <div className="text-5xl font-light text-white">{assessment.credit_score}</div>
            </div>

            <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col items-center justify-center">
              <div className="text-sm text-slate-400 uppercase tracking-widest mb-2">Graph Risk Tier</div>
              <div className={`text-2xl font-semibold ${
                assessment.risk_tier === 'Low Risk' ? 'text-emerald-400' : 
                assessment.risk_tier === 'Medium Risk' ? 'text-amber-400' : 'text-rose-400'
              }`}>
                {assessment.risk_tier}
              </div>
            </div>

            <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col items-center justify-center">
              <div className="text-sm text-slate-400 uppercase tracking-widest mb-2">Policy Output</div>
              <div className={`text-2xl font-semibold ${
                assessment.loan_status === 'Approved' ? 'text-emerald-400' : 
                assessment.loan_status === 'Review' ? 'text-amber-400' : 'text-rose-400'
              }`}>
                {assessment.loan_status}
              </div>
            </div>

            <div className="bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg flex flex-col items-center justify-center">
              <div className="text-sm text-slate-400 uppercase tracking-widest mb-2 text-center">Ledger Hash</div>
              <div className="text-xs font-mono text-slate-300 break-all px-2 text-center">
                {assessment.blockchain_tx_hash}
              </div>
            </div>
            
            <div className="col-span-1 md:col-span-2 lg:col-span-4 bg-slate-800 p-6 rounded-xl border border-slate-700 shadow-lg">
              <h3 className="text-lg font-medium text-slate-200 mb-4">XAI Feature Explanations (SHAP)</h3>
              <div className="h-64">
                <Bar 
                  data={getChartData()} 
                  options={{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: { 
                      y: { grid: { color: '#334155' } },
                      x: { grid: { display: false } }
                    }
                  }} 
                />
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  );
}

export default App;
