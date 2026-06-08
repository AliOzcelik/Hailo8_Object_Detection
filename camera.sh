#!/bin/bash

# RTSP Object Detection Runner Script
# Bu script Hailo ile nesne algılamayı başlatır

# Model dosyası - kendi modelinizin yolunu girin
HEF_MODEL="yolovn.hef"

# Güven eşiği
CONFIDENCE=0.5

# Renkli çıktı için
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=================================${NC}"
echo -e "${GREEN}Hailo RTSP Nesne Algılama${NC}"
echo -e "${GREEN}=================================${NC}"
echo ""

echo -e "${GREEN}Ayarlar:${NC}"
echo "  RTSP URL: $RTSP_URL"
echo "  Model: $HEF_MODEL"
echo "  Güven Eşiği: $CONFIDENCE"
echo ""



# Nesne algılamayı başlat
echo -e "${GREEN}Nesne algılama başlatılıyor...${NC}"
echo -e "${YELLOW}Çıkmak için 'q', ekran görüntüsü için 's' tuşuna basın${NC}"
echo ""

streamlit run app.py

echo ""
echo -e "${GREEN}Uygulama sonlandırıldı.${NC}"
