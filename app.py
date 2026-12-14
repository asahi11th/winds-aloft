import urllib.parse

SUPPORT_EMAIL = "airasahi.11th@gmail.com"

def build_simple_report_mailto(email_to: str) -> str:
    subject = "アプリでエラーが出たことを報告します"
    body = "アプリ使用時にエラーが出ましたので修復をお願いします。"
    query = urllib.parse.urlencode(
        {"subject": subject, "body": body},
        quote_via=urllib.parse.quote,
    )
    return f"mailto:{email_to}?{query}"

# 画面上部（タイトル直下など）に配置する例
st.title("🛫Winds Aloft 予想風 出力🛫")

report_href = build_simple_report_mailto(SUPPORT_EMAIL)
st.markdown(
    f"""
    <div style="margin-bottom: 10px;">
        <span style="font-size: 13px; color: #4A5568; margin-right: 10px;">
            問い合わせ先: <b>{SUPPORT_EMAIL}</b>
        </span>
        <a href="{report_href}" style="
            display: inline-block;
            background-color: #C53030;
            color: #FFFFFF;
            text-decoration: none;
            padding: 6px 14px;
            border-radius: 6px;
            font-size: 13px;
            font-weight: bold;
        ">🚨 エラーを報告する</a>
    </div>
    """,
    unsafe_allow_html=True,
)
