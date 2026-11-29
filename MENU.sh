cat << 'EOF' > ~/kollama_menu.sh
#!/usr/bin/env bash
BOLD="\033[1m"; GREEN="\033[0;32m"; CYAN="\033[0;36m"; YELLOW="\033[1;33m"; RED="\033[0;31m"; MAGENTA="\033[0;35m"; NC="\033[0m"

# Vérifier la commande kollama
CMD="kollama"
command -v kollama >/dev/null 2>&1 || CMD="python3 $(find ~ -name "kollama.py" 2>/dev/null | head -n 1)"

while true; do
  clear
  echo -e "${CYAN}${BOLD}"
  cat << "ASCII"
  _  _  _ ___    __ _  _ __ _ ___ ___
 | || || / __|  / _|| || / _` / __/ __|
 | \\ // \__ \ | (_ | || \__| \__ \__ \
  |_||_|| |___/ \__ |_||_|___|___/___/
         |_|   PANEL INTERACTIF v2.0
ASCII
  echo -e "${YELLOW}================================================================${NC}"
  echo -e "${BOLD}ACTIONS RAPIDES :${NC}"
  echo -e "  ${GREEN}1)${NC} 🚀 Lancer un modèle          (kollama run)"
  echo -e "  ${GREEN}2)${NC} 📥 Télécharger un modèle     (kollama pull)"
  echo -e "  ${GREEN}3)${NC} 📋 Modèles installés         (kollama list)"
  echo -e "  ${GREEN}4)${NC} 🩺 Diagnostic santé          (kollama doctor)"
  echo -e "  ${GREEN}5)${NC} 🛠️ Initialiser répertoires   (kollama init - résout les [KO])"
  echo -e "  ${GREEN}6)${NC} 🌐 Démarrer Serveur API      (kollama serve)"
  echo -e "  ${GREEN}7)${NC} 📊 Monitoring temps réel     (kollama monitor)"
  echo -e "  ${GREEN}8)${NC} ⚡ Benchmark performance     (kollama benchmark)"
  echo -e "  ${GREEN}9)${NC} 🤖 Mode Agent autonome       (kollama agent)"
  echo -e "  ${GREEN}s)${NC} 💻 Shell interactif REPL     (kollama shell)"
  echo -e "${YELLOW}----------------------------------------------------------------${NC}"
  echo -e "${BOLD}EXPLORER LES 10 CATÉGORIES (149 COMMANDES) :${NC}"
  echo -e "  ${MAGENTA}M)${NC} Modèles (19)       ${MAGENTA}I)${NC} Inférence (19)    ${MAGENTA}Q)${NC} Quantization (15)"
  echo -e "  ${MAGENTA}C)${NC} Conversion (15)    ${MAGENTA}S)${NC} Serveur (15)      ${MAGENTA}T)${NC} Entraînement (15)"
  echo -e "  ${MAGENTA}O)${NC} Monitoring (15)    ${MAGENTA}Y)${NC} Système (16)      ${MAGENTA}W)${NC} Workflows (10)"
  echo -e "  ${MAGENTA}P)${NC} Plugins (10)       ${CYAN}*)${NC} Voir tout le Plan (kollama plan)"
  echo -e "  ${RED}q)${NC} Quitter le menu"
  echo -e "${YELLOW}================================================================${NC}"

  read -p "Faites votre choix > " choix

  case "$choix" in
    1)
      read -p "Nom du modèle à lancer (ex: mistralai/Mistral-7B-v0.3) : " m
      [ -n "$m" ] && $CMD run "$m"
      ;;
    2)
      read -p "Nom du modèle à télécharger : " m
      [ -n "$m" ] && $CMD pull "$m"
      ;;
    3)
      $CMD list
      ;;
    4)
      $CMD doctor
      ;;
    5)
      echo -e "${CYAN}Initialisation des répertoires de travail...${NC}"
      $CMD init
      $CMD doctor
      ;;
    6)
      echo -e "${GREEN}Démarrage du serveur API Kollama...${NC}"
      $CMD serve
      ;;
    7)
      $CMD monitor
      ;;
    8)
      read -p "Modèle à benchmarker (ou vide pour CPU/Système) : " m
      if [ -n "$m" ]; then $CMD benchmark "$m"; else $CMD benchmark; fi
      ;;
    9)
      read -p "Prompt ou mission de l'agent : " p
      [ -n "$p" ] && $CMD agent "$p"
      ;;
    s|S)
      $CMD shell
      ;;
    \*)
      $CMD plan
      ;;
    [mM])
      echo -e "${CYAN}Commandes Modèles : browse, clone, cp, export, find, import, info, inspect, list, popular, pull, rename, rm, run, search, show, tag, trending${NC}"
      read -p "Commande modèle à exécuter (ex: browse, search) : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [iI])
      echo -e "${CYAN}Commandes Inférence : generate, stream, embed, answer, summarize, translate, batch, parallel...${NC}"
      read -p "Sous-commande d'inférence : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [qQ])
      if [ "$choix" = "q" ]; then
        echo -e "${GREEN}Au revoir !${NC}"
        exit 0
      else
        echo -e "${CYAN}Commandes Quantization : int4, int8, fp16, fp8, awq, gptq, bnb, quantize, optimize...${NC}"
        read -p "Sous-commande de quantization : " sub
        [ -n "$sub" ] && $CMD $sub
      fi
      ;;
    [cC])
      echo -e "${CYAN}Commandes Conversion : to-gguf, to-onnx, to-tensorrt, to-safetensors, merge, shard...${NC}"
      read -p "Sous-commande de conversion : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [sS])
      echo -e "${CYAN}Commandes Serveur : serve, api, grpc, websocket, docker, k8s, queue, scale, worker...${NC}"
      read -p "Sous-commande serveur : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [tT])
      echo -e "${CYAN}Commandes Entraînement : train, finetune, lora, qlora, dpo, ppo, rlhf, sft, dataset...${NC}"
      read -p "Sous-commande entraînement : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [oO])
      echo -e "${CYAN}Commandes Monitoring : benchmark, profile, monitor, gpu-stats, latency, throughput, memory, logs...${NC}"
      read -p "Sous-commande monitoring : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [yY])
      echo -e "${CYAN}Commandes Système : doctor, init, config, shell, cleanup, update, paths, completion...${NC}"
      read -p "Sous-commande système : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [wW])
      echo -e "${CYAN}Commandes Workflows : agent, rag, chain, dag, function-call, vision, tools, workflow...${NC}"
      read -p "Sous-commande workflow : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    [pP])
      echo -e "${CYAN}Commandes Plugins : plugin-list, plugin-install, adapter, hook, provider, registry...${NC}"
      read -p "Sous-commande plugin : " sub
      [ -n "$sub" ] && $CMD $sub
      ;;
    *)
      echo -e "${RED}Option invalide.${NC}"
      ;;
  esac

  echo ""
  read -p "Appuyez sur Entrée pour revenir au menu..."
done
EOF

chmod +x ~/kollama_menu.sh
~/kollama_menu.sh
