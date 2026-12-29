mkdir "$RUN/single" && cd "$RUN/single" &&
cp "$P9/route.yaml" "$P9/compat.py" . &&
sed 's/ --middleware compat.lab_response//' "$P9/serve.sh" > bare.sh &&
printf 'export CPU_MODEL=%q P9=%q RUN=%q PHASE54_PORT=18010\n' "$CPU_MODEL" "$P9" "$RUN"
