import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Telco Churn Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS (CLEAN SAAS STYLE) ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Nền tổng thể xám nhạt để nổi bật các thẻ trắng */
    .stApp {
        background-color: #f4f6f9;
    }

    /* Thu gọn khoảng trắng thừa trên cùng */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Khung Header chính */
    .app-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        border-radius: 12px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .app-header h1 {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.25rem 0;
    }
    .app-header p {
        font-size: 0.92rem;
        color: #64748b;
        margin: 0;
    }

    /* Tùy chỉnh thanh Tabs dạng nút bo tròn */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #e2e8f0;
        padding: 5px;
        border-radius: 10px;
        width: fit-content;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 38px;
        padding: 0 20px;
        border-radius: 7px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #475569;
        background-color: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #1e40af !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Thẻ Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
    }

    /* Khung Form nhập liệu */
    div[data-testid="stForm"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }

    /* Tiêu đề nhóm trong Form */
    .form-section-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: #1e293b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        padding-bottom: 0.5rem;
        margin-bottom: 0.75rem;
        border-bottom: 2px solid #f1f5f9;
    }

    /* Thẻ giải thích yếu tố rủi ro / bảo vệ */
    .driver-card-risk {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #dc2626;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.9rem;
        color: #7f1d1d;
    }
    .driver-card-safe {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.9rem;
        color: #14532d;
    }

    /* Sidebar tinh gọn */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .sidebar-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 12px;
        font-size: 0.88rem;
        color: #334155;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Không thể tải file 'churn_pipeline.pkl'. Chi tiết lỗi: {e}")
    st.stop()

# ==================== HELPER FUNCTIONS ====================
def get_retention_policy(prob, contract="Month-to-month", monthly_charges=70.0, tech_support="No"):
    if prob < 0.4:
        return "Thấp", "success", "Khách hàng ổn định. Duy trì chăm sóc định kỳ và ưu đãi tích điểm."
    elif prob < 0.7:
        return "Trung bình", "warning", "Cần theo dõi. Gửi khảo sát hài lòng và tặng voucher giảm 10% kỳ cước tới."
    else:
        actions = ["Gọi điện CSKH trực tiếp trong 24h."]
        if contract == "Month-to-month":
            actions.append("Đề xuất chuyển sang hợp đồng 1 năm kèm ưu đãi giảm 15%.")
        if monthly_charges > 70:
            actions.append("Tư vấn gói cước tối ưu hơn hoặc tặng thêm dung lượng.")
        if tech_support == "No":
            actions.append("Tặng miễn phí 3 tháng gói TechSupport.")
        return "Cao", "error", " ".join(actions)

def get_risk_drivers(tenure, contract, monthly_charges, internet, online_sec, tech_support, payment):
    risks, protections = [], []

    if contract == "Month-to-month":
        risks.append("Hợp đồng ngắn hạn theo tháng (<b>Month-to-month</b>) — dễ hủy dịch vụ bất kỳ lúc nào.")
    else:
        protections.append(f"Hợp đồng dài hạn (<b>{contract}</b>) — mức độ cam kết cao.")

    if tenure < 12:
        risks.append(f"Thời gian sử dụng ngắn (<b>{tenure} tháng</b>) — nhóm khách mới có tỷ lệ rời bỏ cao.")
    elif tenure >= 24:
        protections.append(f"Khách hàng gắn bó lâu năm (<b>{tenure} tháng</b>).")

    if monthly_charges > 70:
        risks.append(f"Cước hàng tháng cao (<b>${monthly_charges:.2f}</b>) — dễ nhạy cảm về giá.")
    else:
        protections.append(f"Mức cước hàng tháng hợp lý (<b>${monthly_charges:.2f}</b>).")

    if internet == "Fiber optic":
        risks.append("Sử dụng gói <b>Fiber optic</b> — nhóm có tỷ lệ Churn cao nhất lịch sử.")
    if tech_support == "No":
        risks.append("Chưa đăng ký hỗ trợ kỹ thuật (<b>TechSupport = No</b>).")
    elif tech_support == "Yes":
        protections.append("Đã đăng ký gói hỗ trợ kỹ thuật (<b>TechSupport</b>).")
    if online_sec == "No":
        risks.append("Chưa dùng dịch vụ bảo mật (<b>OnlineSecurity = No</b>).")
    if payment == "Electronic check":
        risks.append("Thanh toán thủ công qua <b>Electronic check</b>.")

    return risks, protections

def create_gauge_chart(prob):
    pct = prob * 100
    bar_color = "#16a34a" if pct < 40 else ("#d97706" if pct < 70 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 38, "color": "#0f172a", "family": "Inter"}},
        title={"text": "Xác suất rời bỏ (Churn)", "font": {"size": 15, "color": "#475569", "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#cbd5e1"},
            "bar": {"color": bar_color, "thickness": 0.7},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#dcfce7"},
                {"range": [40, 70], "color": "#fef3c7"},
                {"range": [70, 100], "color": "#fee2e2"}
            ],
            "threshold": {
                "line": {"color": "#0f172a", "width": 3},
                "thickness": 0.8,
                "value": 70
            }
        }
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("### Telco Churn AI")
    st.markdown("""
    <div class="sidebar-box">
        <b>Cấu hình Mô hình</b><br><br>
        • <b>Thuật toán:</b> Random Forest (GridSearchCV)<br>
        • <b>Cân bằng dữ liệu:</b> SMOTE (tập Train)<br>
        • <b>Chỉ số ưu tiên:</b> Recall & F1-Score
    </div>
    <div class="sidebar-box">
        <b>Ngưỡng cảnh báo</b><br><br>
        • <span style="color:#16a34a;font-weight:600;">Thấp:</span> < 40%<br>
        • <span style="color:#d97706;font-weight:600;">Trung bình:</span> 40% – 70%<br>
        • <span style="color:#dc2626;font-weight:600;">Cao:</span> ≥ 70%
    </div>
    """, unsafe_allow_html=True)
    st.caption("DT02 • Telco Customer Churn Prediction")

# ==================== MAIN HEADER ====================
st.markdown("""
<div class="app-header">
    <h1>Hệ thống Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ</h1>
    <p>Phân tích xác suất Churn theo thời gian thực, giải thích nguyên nhân rủi ro và ước tính doanh thu cần bảo vệ.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Dự báo đơn lẻ", "Dự báo hàng loạt & Phân tích doanh thu"])

# ==================== TAB 1: DỰ BÁO ĐƠN LẺ ====================
with tab1:
    col_b1, col_b2, _ = st.columns([1.2, 1.2, 3])
    if col_b1.button("Nạp mẫu: Rủi ro CAO", use_container_width=True):
        st.session_state.update({"tenure": 2, "contract": "Month-to-month", "monthly": 95.0, "tech": "No"})
    if col_b2.button("Nạp mẫu: Rủi ro THẤP", use_container_width=True):
        st.session_state.update({"tenure": 60, "contract": "Two year", "monthly": 45.0, "tech": "Yes"})

    with st.form("single_predict_form"):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="form-section-title">1. Hợp đồng & Cước phí</div>', unsafe_allow_html=True)
            tenure = st.number_input("Thời gian sử dụng (tháng)", 0, 72, st.session_state.get("tenure", 12))
            contract = st.selectbox(
                "Loại hợp đồng", ["Month-to-month", "One year", "Two year"],
                index=["Month-to-month", "One year", "Two year"].index(st.session_state.get("contract", "Month-to-month"))
            )
            monthly_charges = st.number_input("Cước hàng tháng ($)", 18.0, 120.0, st.session_state.get("monthly", 70.0))
            total_charges = tenure * monthly_charges

        with c2:
            st.markdown('<div class="form-section-title">2. Dịch vụ sử dụng</div>', unsafe_allow_html=True)
            internet = st.selectbox("Dịch vụ Internet", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("Bảo mật trực tuyến (OnlineSecurity)", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox(
                "Hỗ trợ kỹ thuật (TechSupport)", ["No", "Yes", "No internet service"],
                index=["No", "Yes", "No internet service"].index(st.session_state.get("tech", "No"))
            )
            payment = st.selectbox("Phương thức thanh toán", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])

        with c3:
            st.markdown('<div class="form-section-title">3. Hồ sơ khách hàng</div>', unsafe_allow_html=True)
            paperless = st.selectbox("Hóa đơn điện tử (PaperlessBilling)", ["Yes", "No"])
            senior = st.selectbox("Khách hàng cao tuổi (SeniorCitizen)", [0, 1])
            partner = st.selectbox("Có người thân / vợ chồng (Partner)", ["No", "Yes"])
            dependents = st.selectbox("Có người phụ thuộc (Dependents)", ["No", "Yes"])

        st.write("")
        submitted = st.form_submit_button("Phân tích & Dự báo ngay", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "tenure": tenure, "Contract": contract, "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges, "InternetService": internet,
            "OnlineSecurity": online_sec, "TechSupport": tech_support,
            "PaymentMethod": payment, "PaperlessBilling": paperless,
            "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "gender": "Male", "PhoneService": "Yes", "MultipleLines": "No",
            "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "No", "StreamingMovies": "No"
        }])

        prob = model.predict_proba(input_df)[0][1]
        pred_label = "Có (Yes)" if prob >= 0.5 else "Không (No)"
        level, status_type, policy = get_retention_policy(prob, contract, monthly_charges, tech_support)
        risks, protections = get_risk_drivers(tenure, contract, monthly_charges, internet, online_sec, tech_support, payment)

        st.write("")
        with st.container(border=True):
            col_gauge, col_info = st.columns([1.05, 1.45], gap="large")
            with col_gauge:
                st.plotly_chart(create_gauge_chart(prob), use_container_width=True)
            with col_info:
                st.markdown("#### Kết quả đánh giá")
                m1, m2 = st.columns(2)
                m1.metric("Dự báo rời bỏ (Churn)", pred_label)
                m2.metric("Mức độ cảnh báo", level)
                st.write("")
                getattr(st, status_type)(f"**Đề xuất giữ chân:** {policy}")

        st.write("")
        rc1, rc2 = st.columns(2, gap="medium")
        with rc1:
            st.markdown("#### Yếu tố làm tăng rủi ro")
            if risks:
                for r in risks:
                    st.markdown(f'<div class="driver-card-risk">{r}</div>', unsafe_allow_html=True)
            else:
                st.info("Không ghi nhận yếu tố rủi ro nổi bật.")
        with rc2:
            st.markdown("#### Yếu tố giữ chân khách hàng")
            if protections:
                for p in protections:
                    st.markdown(f'<div class="driver-card-safe">{p}</div>', unsafe_allow_html=True)
            else:
                st.warning("Chưa có yếu tố gắn kết mạnh.")

# ==================== TAB 2: DỰ BÁO HÀNG LOẠT & PHÂN TÍCH DOANH THU ====================
with tab2:
    with st.container(border=True):
        st.markdown("#### Tải lên danh sách khách hàng (.csv)")
        uploaded_file = st.file_uploader(
            "Chọn file CSV có cấu trúc giống tập Telco Customer Churn",
            type=["csv"],
            label_visibility="collapsed"
        )

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            df_work = df_raw.copy()

            customer_ids = df_work["customerID"] if "customerID" in df_work.columns else df_work.index
            df_features = df_work.drop(columns=[c for c in ["customerID", "Churn"] if c in df_work.columns])

            if "TotalCharges" in df_features.columns:
                df_features["TotalCharges"] = pd.to_numeric(df_features["TotalCharges"], errors="coerce").fillna(0)

            probs = model.predict_proba(df_features)[:, 1]

            policies = [
                get_retention_policy(
                    p,
                    row.get("Contract", "Month-to-month"),
                    row.get("MonthlyCharges", 70.0),
                    row.get("TechSupport", "No")
                )[2]
                for p, (_, row) in zip(probs, df_work.iterrows())
            ]

            df_result = pd.DataFrame({
                "customerID": customer_ids,
                "Contract": df_work.get("Contract", ""),
                "tenure": df_work.get("tenure", 0),
                "MonthlyCharges": pd.to_numeric(df_work.get("MonthlyCharges", 0), errors="coerce").fillna(0),
                "Xac_suat_Churn": np.round(probs, 4),
                "Muc_canh_bao": pd.cut(probs, bins=[-0.01, 0.4, 0.7, 1.01], labels=["Thấp", "Trung bình", "Cao"]),
                "Goi_y_giu_chan": policies
            })

            df_high_risk = df_result[df_result["Xac_suat_Churn"] >= 0.70].sort_values(by="Xac_suat_Churn", ascending=False)

            monthly_rev_risk = df_high_risk["MonthlyCharges"].sum()
            annual_rev_risk = monthly_rev_risk * 12

            st.write("")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng số khách hàng", f"{len(df_result):,}")
            m2.metric("Khách rủi ro cao (>= 70%)", f"{len(df_high_risk):,}", f"{(len(df_high_risk) / len(df_result) * 100):.1f}%")
            m3.metric("Doanh thu rủi ro / tháng", f"${monthly_rev_risk:,.0f}")
            m4.metric("Doanh thu rủi ro / năm", f"${annual_rev_risk:,.0f}")

            st.write("")
            ch1, ch2 = st.columns(2, gap="medium")
            with ch1:
                with st.container(border=True):
                    tier_counts = df_result["Muc_canh_bao"].value_counts().reindex(["Thấp", "Trung bình", "Cao"]).reset_index()
                    tier_counts.columns = ["Mức cảnh báo", "Số lượng"]
                    fig_pie = px.pie(
                        tier_counts, names="Mức cảnh báo", values="Số lượng", hole=0.5,
                        title="Tỷ lệ khách hàng theo Mức độ rủi ro",
                        color="Mức cảnh báo",
                        color_discrete_map={"Thấp": "#16a34a", "Trung bình": "#d97706", "Cao": "#dc2626"}
                    )
                    fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=45, b=10, l=10, r=10))
                    st.plotly_chart(fig_pie, use_container_width=True)

            with ch2:
                with st.container(border=True):
                    fig_hist = px.histogram(
                        df_result, x="Xac_suat_Churn", nbins=20,
                        title="Phân bố Xác suất rời bỏ (Churn Probability)",
                        labels={"Xac_suat_Churn": "Xác suất Churn", "count": "Số lượng"},
                        color_discrete_sequence=["#2563eb"]
                    )
                    fig_hist.add_vline(x=0.70, line_dash="dash", line_color="#dc2626", annotation_text="Ngưỡng cao (70%)")
                    fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=45, b=10, l=10, r=10))
                    st.plotly_chart(fig_hist, use_container_width=True)

            st.write("")
            with st.container(border=True):
                st.markdown("#### Danh sách Top khách hàng có xác suất Churn >= 70%")
                st.dataframe(df_high_risk, use_container_width=True, hide_index=True)

                csv_data = df_high_risk.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Tải xuống ket_qua_churn.csv",
                    data=csv_data,
                    file_name="ket_qua_churn.csv",
                    mime="text/csv",
                    type="primary"
                )
        except Exception as e:
            st.error(f"Lỗi khi xử lý file CSV. Vui lòng kiểm tra file có đủ các cột dữ liệu của tập Telco không. Chi tiết: {e}")
