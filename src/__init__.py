"""Telegram-бот: DeepSeek + yt-dlp."""

import warnings

# trafilatura тянет urllib3 с необязательным SOCKS-предупреждением;
# оно не относится к работе бота и засоряет JSON-логи при старте.
warnings.filterwarnings("ignore", message=r".*SOCKS support in urllib3.*")
