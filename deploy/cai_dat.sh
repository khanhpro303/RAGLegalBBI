#!/usr/bin/env bash
# Cài bot lên máy chủ AlmaLinux, Rocky hoặc RHEL 8 trở lên, chạy bằng quyền root:
#
#   bash cai_dat.sh          cài mới, hoặc cập nhật mã nguồn; đứt giữa chừng thì chạy lại
#   bash cai_dat.sh khoa     nhập địa chỉ API và key
#   bash cai_dat.sh chay     kiểm tra API rồi bật bot
#   bash cai_dat.sh tunnel   nối vào Cloudflare Tunnel, để mở bot bằng tên miền
#
# Mọi thứ nằm trong /opt/RAGLegalBBI. Bot chỉ nghe ở 127.0.0.1, không mở cổng ra ngoài.
set -euo pipefail
umask 022

THU_MUC=/opt/RAGLegalBBI
KHO_MA=https://github.com/khanhpro303/RAGLegalBBI
DU_LIEU=${DU_LIEU:-https://huggingface.co/AnTrc2/R2AI2026-BUILD-AI-LEGAL-ASSISTANT/resolve/main/data.zip}
TAI_KHOAN=phapluat
DICH_VU=tro-ly-phap-luat
CAN_O_DIA_GB=16
GOC=$THU_MUC/data/goc      # dữ liệu gốc, xóa sau khi tạo xong kho
PY=$THU_MUC/venv/bin/python

buoc() { printf '\n== %s\n' "$*"; }
dung() { printf '\nDỪNG: %s\n' "$*" >&2; exit 1; }

doc_env() {
    "$PY" -c 'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get(sys.argv[2]) or "")' \
        "$THU_MUC/.env" "$1"
}

ghi_env() {    # giá trị đi qua biến môi trường, để key không hiện trong danh sách tiến trình
    GIA_TRI=$2 "$PY" -c 'import os, sys; from dotenv import set_key; set_key(sys.argv[1], sys.argv[2], os.environ["GIA_TRI"])' \
        "$THU_MUC/.env" "$1"
    chown "root:$TAI_KHOAN" "$THU_MUC/.env"
    chmod 640 "$THU_MUC/.env"
}

# Chạy việc nặng bằng tài khoản của bot, có trần RAM và nhường CPU, ổ đĩa cho dự án khác
chay_nhe() {
    systemd-run --quiet --scope --uid="$TAI_KHOAN" -p MemoryMax=3G -p CPUWeight=20 \
        nice -n 15 ionice -c 3 "$@"
}

tim_python() {    # bỏ qua bản Python cài riêng trong /root, vì tài khoản của bot không đọc được
    local p PATH=/usr/local/bin:/usr/bin
    for p in python3.12 python3.13 python3.11; do
        command -v "$p" && return
    done
    return 1
}

cai_goi() {
    buoc "Kiểm tra gói hệ thống"
    local thieu=()
    command -v git >/dev/null || thieu+=(git)
    command -v unzip >/dev/null || thieu+=(unzip)
    tim_python >/dev/null || thieu+=(python3.12)
    if ((${#thieu[@]})); then
        echo "Cài thêm: ${thieu[*]}"
        dnf install -y "${thieu[@]}"
    fi
    echo "Dùng $(tim_python)"
}

cai_ma_nguon() {
    buoc "Mã nguồn và thư viện"
    id "$TAI_KHOAN" >/dev/null 2>&1 ||
        useradd --system --home-dir "$THU_MUC" --no-create-home --shell /sbin/nologin "$TAI_KHOAN"
    if [[ -d $THU_MUC/.git ]]; then
        git -C "$THU_MUC" pull --ff-only
    else
        git clone "$KHO_MA" "$THU_MUC"
    fi
    [[ -x $PY ]] || "$(tim_python)" -m venv "$THU_MUC/venv"
    "$PY" -m pip install --quiet --disable-pip-version-check -r "$THU_MUC/requirements.txt"
    install -d -o "$TAI_KHOAN" -g "$TAI_KHOAN" -m 750 "$THU_MUC/data"
}

tao_env() {
    [[ -e $THU_MUC/.env ]] && return
    buoc "Tạo file cấu hình"
    install -m 640 -o root -g "$TAI_KHOAN" "$THU_MUC/.env.example" "$THU_MUC/.env"
    local cong
    cong=$("$PY" - <<'PYTHON'
import socket
for cong in range(8000, 8100):
    with socket.socket() as s:
        try:
            s.bind(("0.0.0.0", cong))
        except OSError:
            continue
    print(cong)
    break
PYTHON
)
    [[ $cong ]] || dung "Các cổng 8000 đến 8099 đều đang có chương trình dùng."
    ghi_env HOST 127.0.0.1
    ghi_env PORT "$cong"
    ghi_env APP_USERS "ketoan:$("$PY" -c 'import secrets; print(secrets.token_urlsafe(12))')"
    echo "Bot sẽ dùng cổng $cong, là cổng đang trống."
}

tao_kho() {
    [[ -e $THU_MUC/data/kho.sqlite ]] && return
    buoc "Kho luật: tải dữ liệu gốc (vài GB)"
    local da_co trong
    install -d -o "$TAI_KHOAN" -g "$TAI_KHOAN" "$GOC"
    da_co=$(du -s --block-size=1G "$GOC" | cut -f1)
    trong=$(df --output=avail --block-size=1G "$GOC" | tail -1)
    ((trong + da_co >= CAN_O_DIA_GB)) || dung "Cần $CAN_O_DIA_GB GB ổ trống lúc cài, hiện còn $trong GB."

    if [[ ! -e $GOC/data.zip ]]; then
        curl -fL --retry 5 -C - "$DU_LIEU" -o "$GOC/data.zip.dang_tai" ||
            dung "Tải chưa xong. Chạy lại lệnh này để tải tiếp."
        mv "$GOC/data.zip.dang_tai" "$GOC/data.zip"
    fi

    buoc "Kho luật: giải nén và chuyển đổi"
    local ten duong_dan
    for ten in faiss.index chunks.json; do
        duong_dan=$(unzip -Z1 "$GOC/data.zip" | grep -E "(^|/)${ten/./\\.}\$" | head -1) ||
            dung "Không thấy $ten trong data.zip. Xóa $GOC/data.zip rồi chạy lại."
        unzip -o -j -q "$GOC/data.zip" "$duong_dan" -d "$GOC"
    done
    chown "$TAI_KHOAN:$TAI_KHOAN" "$GOC"/*
    rm -f "$GOC/kho.sqlite"    # còn lại từ lần chạy trước chưa đạt kiểm tra

    cd "$THU_MUC"
    chay_nhe "$PY" -m pipeline.tao_kho "$GOC" | tee "$GOC/ket_qua.txt"
    "$PY" - "$GOC/ket_qua.txt" <<'PYTHON' || dung "Kho không khớp dữ liệu gốc nên chưa được dùng. Gửi lại các dòng trên cho người bảo trì."
import re, sys
khop = re.search(r"khớp ([\d.]+)%", open(sys.argv[1], encoding="utf-8").read())
sys.exit(not khop or float(khop[1]) < 95)
PYTHON
    mv "$GOC/kho.sqlite" "$THU_MUC/data/kho.sqlite"
    rm -rf "$GOC"
}

cai_dat() {
    cai_goi
    cai_ma_nguon
    tao_env
    tao_kho
    install -m 644 "$THU_MUC/deploy/$DICH_VU.service" "/etc/systemd/system/$DICH_VU.service"
    systemctl daemon-reload
    buoc "Đã cài xong. Còn hai lệnh nữa để bật bot"
    echo "Nhập API key:     bash $THU_MUC/deploy/cai_dat.sh khoa"
    echo "Kiểm tra và bật:  bash $THU_MUC/deploy/cai_dat.sh chay"
}

hoi() {    # hoi TEN_BIEN "nhãn" [an]
    local cu moi hien
    cu=$(doc_env "$1")
    hien=$cu
    [[ ${3:-} ]] && hien="giữ key cũ"
    if [[ ${3:-} ]]; then
        read -rsp "$2 [$hien]: " moi
        echo
    else
        read -rp "$2 [$hien]: " moi
    fi
    [[ -z $moi ]] || ghi_env "$1" "$moi"
}

nhap_khoa() {
    echo "Bấm Enter để giữ giá trị trong ngoặc vuông. Key không hiện ra khi gõ hoặc dán."
    buoc "Embedding, bắt buộc là mô hình Qwen3-Embedding-0.6B"
    hoi EMBEDDING_BASE_URL "Địa chỉ API"
    hoi EMBEDDING_MODEL_NAME "Tên mô hình"
    hoi EMBEDDING_API_KEY "Key" an
    buoc "Mô hình trả lời"
    hoi CHAT_BASE_URL "Địa chỉ API"
    hoi CHAT_MODEL_NAME "Tên mô hình"
    hoi CHAT_API_KEY "Key" an
    hoi CHAT_DISABLE_THINKING "Gửi tham số tắt thinking của Qwen3 tự host, on hoặc off (API thuê ngoài: off)"
    echo
    echo "Đã lưu. Kiểm tra và bật bot: bash $THU_MUC/deploy/cai_dat.sh chay"
}

chay() {
    [[ -e $THU_MUC/data/kho.sqlite ]] || dung "Chưa có kho luật. Chạy lại lệnh cài trước."
    cd "$THU_MUC"
    buoc "Kiểm tra API bằng một câu hỏi thật"
    chay_nhe "$PY" -m pipeline.kiem_tra || dung "Chưa đạt nên chưa bật bot. Sửa bằng: bash $THU_MUC/deploy/cai_dat.sh khoa"

    buoc "Bật bot"
    systemctl enable --quiet "$DICH_VU"
    systemctl restart "$DICH_VU"
    local cong i
    cong=$(doc_env PORT)
    for ((i = 0; i < 30; i++)); do
        if curl -fs -o /dev/null "http://127.0.0.1:$cong/health"; then
            echo "Bot đang chạy ở 127.0.0.1:$cong và tự bật lại khi máy khởi động."
            echo "Xem thử từ máy tính của bạn: ssh -L $cong:127.0.0.1:$cong root@<IP-VPS>"
            echo "rồi mở http://localhost:$cong. Tài khoản ở dòng APP_USERS trong $THU_MUC/.env"
            return
        fi
        sleep 2
    done
    journalctl -u "$DICH_VU" -n 20 --no-pager
    dung "Bot không khởi động được, xem các dòng trên."
}

noi_tunnel() {
    local ten=legalbot-tunnel nguon dan token luc i
    nguon=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    PATH=/usr/local/bin:/usr/bin command -v cloudflared >/dev/null ||
        dung "Chưa có cloudflared, xem https://developers.cloudflare.com/tunnel/downloads/"
    echo "Dán cả lệnh cài mà Cloudflare đưa ra, hoặc chỉ token, rồi bấm Enter. Nội dung không hiện ra."
    read -rsp "> " dan
    echo
    token=$(grep -oE 'eyJ[A-Za-z0-9+/_=-]{50,}' <<<"$dan" | head -1) || dung "Không thấy token trong phần vừa dán."

    id "$ten" >/dev/null 2>&1 || useradd --system --no-create-home --shell /sbin/nologin "$ten"
    install -d -m 750 -o root -g "$ten" "/etc/$ten"
    install -m 640 -o root -g "$ten" /dev/null "/etc/$ten/token"
    printf '%s' "$token" >"/etc/$ten/token"
    install -m 644 "$nguon/$ten.service" "/etc/systemd/system/$ten.service"
    systemctl daemon-reload
    systemctl enable --quiet "$ten"
    luc=$(date '+%Y-%m-%d %H:%M:%S')
    systemctl restart "$ten"
    for ((i = 0; i < 30; i++)); do
        if grep -q "Registered tunnel connection" <<<"$(journalctl -u "$ten" --since "$luc" --no-pager)"; then
            echo "Tunnel đã nối với Cloudflare và tự nối lại khi máy khởi động."
            return
        fi
        sleep 2
    done
    journalctl -u "$ten" --since "$luc" -n 20 --no-pager
    dung "Tunnel chưa nối được, xem các dòng trên."
}

((EUID == 0)) || dung "Cần chạy bằng quyền root."
case ${1:-cai} in
    cai) cai_dat ;;
    khoa) nhap_khoa ;;
    chay) chay ;;
    tunnel) noi_tunnel ;;
    *) dung "Không có lệnh '$1'. Dùng: cai_dat.sh, hoặc thêm khoa, chay, tunnel" ;;
esac
