curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' http://127.0.0.1:8010/health &&
  phase54_measure on &&
  phase54_compare
