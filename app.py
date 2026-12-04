import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Hệ thống Dự báo Customer Churn", layout="wide")

# CSS tinh gọn giúp các thẻ Metric nổi bật và sạch sẽ hơn
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e2e8f0;
        padding: 14px 18px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("churn_pipeline.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Không thể tải file 'churn_pipeline.pkl'. Chi tiết lỗi: {e}")
    st.stop()

# Hàm phân tầng cảnh báo & gợi ý chính sách giữ chân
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

# Hàm giải thích các yếu tố gây rủi ro & yếu tố bảo vệ (Risk Drivers)
def get_risk_drivers(tenure, contract, monthly_charges, internet, online_sec, tech_support, payment):
    risks = []
    protections = []

    if contract == "Month-to-month":
        risks.append("Hợp đồng ngắn hạn theo tháng (**Month-to-month**), khách hàng dễ hủy dịch vụ bất cứ lúc nào.")
    else:
        protections.append(f"Đang sử dụng hợp đồng dài hạn (**{contract}**), mức độ gắn bó cao.")

    if tenure < 12:
        risks.append(f"Thời gian sử dụng ngắn (**{tenure} tháng**), thuộc nhóm khách hàng mới dễ rời bỏ.")
    elif tenure >= 24:
        protections.append(f"Khách hàng lâu năm (**{tenure} tháng**), độ trung thành tốt.")

    if monthly_charges > 70:
        risks.append(f"Mức cước hàng tháng cao (**${monthly_charges:.2f}**), dễ nhạy cảm về giá.")
    else:
        protections.append(f"Mức cước hợp lý (**${monthly_charges:.2f}**/tháng).")

    if internet == "Fiber optic":
        risks.append("Đang dùng gói **Fiber optic** (nhóm có tỷ lệ rời bỏ cao nhất trong dữ liệu lịch sử).")
    if tech_support == "No":
        risks.append("Chưa đăng ký hỗ trợ kỹ thuật (**TechSupport = No**).")
    elif tech_support == "Yes":
        protections.append("Có đăng ký gói hỗ trợ kỹ thuật (**TechSupport**).")
    if online_sec == "No":
        risks.append("Chưa sử dụng dịch vụ bảo mật (**OnlineSecurity = No**).")
    if payment == "Electronic check":
        risks.append("Thanh toán thủ công qua **Electronic check** (tỷ lệ Churn cao hơn thanh toán tự động).")

    return risks, protections

# Hàm vẽ đồng hồ đo rủi ro (Gauge Chart)
def create_gauge_chart(prob):
    pct = prob * 100
    bar_color = "#16a34a" if pct < 40 else ("#d97706" if pct < 70 else "#dc2626")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "%", "font": {"size": 36}},
        title={"text": "Xác suất rời bỏ (Churn)", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": bar_color},
            "steps": [
                {"range": [0, 40], "color": "#dcfce7"},
                {"range": [40, 70], "color": "#fef3c7"},
                {"range": [70, 100], "color": "#fee2e2"}
            ],
            "threshold": {
                "line": {"color": "#1e293b", "width": 3},
                "thickness": 0.75,
                "value": 70
            }
        }
    ))
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=40, b=10))
    return fig

st.title("Hệ thống Dự báo & Cảnh báo Khách hàng Rời bỏ Dịch vụ")

with st.sidebar:
    st.header("Thông tin Mô hình")
    st.write("- **Thuật toán:** Random Forest (GridSearchCV)")
    st.write("- **Xử lý lệch lớp:** SMOTE (chỉ trên tập Train)")
    st.write("- **Chỉ số ưu tiên:** Recall & F1-Score")
    st.divider()
    st.caption("DT02 - Telco Customer Churn Prediction")

tab1, tab2 = st.tabs(["Dự báo đơn lẻ", "Dự báo hàng loạt & Phân tích doanh thu"])

# ==================== TAB 1: DỰ BÁO ĐƠN LẺ ====================
with tab1:
    st.subheader("Nhập thông tin khách hàng")

    col_btn1, col_btn2, _ = st.columns([1, 1, 2])
    if col_btn1.button("Nạp ca biên: Rủi ro CAO"):
        st.session_state.update({"tenure": 2, "contract": "Month-to-month", "monthly": 95.0, "tech": "No"})
    if col_btn2.button("Nạp ca biên: Rủi ro THẤP"):
        st.session_state.update({"tenure": 60, "contract": "Two year", "monthly": 45.0, "tech": "Yes"})

    with st.form("single_predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Thời gian sử dụng (tháng)", 0, 72, st.session_state.get("tenure", 12))
            contract = st.selectbox("Loại hợp đồng", ["Month-to-month", "One year", "Two year"],
                                    index=["Month-to-month", "One year", "Two year"].index(st.session_state.get("contract", "Month-to-month")))
            monthly_charges = st.number_input("Cước hàng tháng ($)", 18.0, 120.0, st.session_state.get("monthly", 70.0))
            total_charges = tenure * monthly_charges
        with c2:
            internet = st.selectbox("Dịch vụ Internet", ["Fiber optic", "DSL", "No"])
            online_sec = st.selectbox("Bảo mật trực tuyến (OnlineSecurity)", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Hỗ trợ kỹ thuật (TechSupport)", ["No", "Yes", "No internet service"],
                                        index=["No", "Yes", "No internet service"].index(st.session_state.get("tech", "No")))
            payment = st.selectbox("Phương thức thanh toán", [
                "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
            ])
        with c3:
            paperless = st.selectbox("Hóa đơn điện tử (PaperlessBilling)", ["Yes", "No"])
            senior = st.selectbox("Khách hàng cao tuổi (SeniorCitizen)", [0, 1])
            partner = st.selectbox("Có người thân/vợ chồng (Partner)", ["No", "Yes"])
            dependents = st.selectbox("Có người phụ thuộc (Dependents)", ["No", "Yes"])

        submitted = st.form_submit_button("Dự báo ngay", type="primary")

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

        st.divider()
        col_gauge, col_info = st.columns([1.1, 1.4])

        with col_gauge:
            st.plotly_chart(create_gauge_chart(prob), use_container_width=True)

        with col_info:
            m1, m2 = st.columns(2)
            m1.metric("Dự báo rời bỏ (Churn)", pred_label)
            m2.metric("Mức độ cảnh báo", level)
            st.write("")
            getattr(st, status_type)(f"**Gợi ý chính sách giữ chân:** {policy}")

        # Giải thích nguyên nhân rủi ro (Risk Drivers)
        st.subheader("Giải thích yếu tố tác động (Risk Drivers)")
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("**Yếu tố làm tăng rủi ro rời bỏ:**")
            if risks:
                for r in risks:
                    st.markdown(f"- {r}")
            else:
                st.markdown("- Không ghi nhận yếu tố rủi ro nổi bật.")
        with rc2:
            st.markdown("**Yếu tố giữ chân khách hàng:**")
            if protections:
                for p in protections:
                    st.markdown(f"- {p}")
            else:
                st.markdown("- Chưa có yếu tố gắn kết mạnh.")

# ==================== TAB 2: DỰ BÁO HÀNG LOẠT & PHÂN TÍCH DOANH THU ====================
with tab2:
    st.subheader("Tải lên danh sách khách hàng (.csv)")
    uploaded_file = st.file_uploader("Chọn file CSV có cấu trúc giống tập Telco Customer Churn", type=["csv"])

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

            # Tính toán Doanh thu có nguy cơ mất (Revenue at Risk)
            monthly_rev_risk = df_high_risk["MonthlyCharges"].sum()
            annual_rev_risk = monthly_rev_risk * 12

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng số khách hàng", f"{len(df_result):,}")
            m2.metric("Khách rủi ro cao (>= 70%)", f"{len(df_high_risk):,}", f"{(len(df_high_risk) / len(df_result) * 100):.1f}%")
            m3.metric("Doanh thu rủi ro / tháng", f"${monthly_rev_risk:,.0f}")
            m4.metric("Doanh thu rủi ro / năm", f"${annual_rev_risk:,.0f}")

            st.divider()

            # 2 biểu đồ phân bổ trực quan cạnh nhau
            ch1, ch2 = st.columns(2)
            with ch1:
                tier_counts = df_result["Muc_canh_bao"].value_counts().reindex(["Thấp", "Trung bình", "Cao"]).reset_index()
                tier_counts.columns = ["Mức cảnh báo", "Số lượng"]
                fig_pie = px.pie(
                    tier_counts, names="Mức cảnh báo", values="Số lượng", hole=0.45,
                    title="Tỷ lệ khách hàng theo Mức độ rủi ro",
                    color="Mức cảnh báo",
                    color_discrete_map={"Thấp": "#16a34a", "Trung bình": "#d97706", "Cao": "#dc2626"}
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with ch2:
                fig_hist = px.histogram(
                    df_result, x="Xac_suat_Churn", nbins=20,
                    title="Phân bố Xác suất rời bỏ (Churn Probability)",
                    labels={"Xac_suat_Churn": "Xác suất Churn", "count": "Số lượng khách hàng"},
                    color_discrete_sequence=["#2563eb"]
                )
                fig_hist.add_vline(x=0.70, line_dash="dash", line_color="#dc2626", annotation_text="Ngưỡng cao (70%)")
                st.plotly_chart(fig_hist, use_container_width=True)

            st.write("### Danh sách Top khách hàng có xác suất Churn >= 70%")
            st.dataframe(df_high_risk, use_container_width=True)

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
