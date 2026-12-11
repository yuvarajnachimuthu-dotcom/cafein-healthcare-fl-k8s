#!/bin/bash
set -e
cd "$(dirname "$0")"

openssl genrsa -out ca.key 4096
openssl req -x509 -new -nodes -key ca.key -sha256 -days 365 \
  -subj "/C=CH/ST=Geneva/O=CAFEIN-Health/CN=CAFEIN-Root-CA" -out ca.crt

openssl genrsa -out server.key 2048
cat > server.ext << EXT
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt_names
[alt_names]
DNS.1 = localhost
DNS.2 = fl-server
DNS.3 = fl-server.cafein-fl.svc.cluster.local
IP.1 = 127.0.0.1
EXT

openssl req -new -key server.key \
  -subj "/C=CH/ST=Geneva/O=CAFEIN-Health/CN=fl-server" -out server.csr
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 365 -sha256 -extfile server.ext

for NODE in hospital_a hospital_b hospital_c; do
  openssl genrsa -out ${NODE}.key 2048
  openssl req -new -key ${NODE}.key \
    -subj "/C=CH/ST=Geneva/O=CAFEIN-Health/CN=${NODE}" -out ${NODE}.csr
  openssl x509 -req -in ${NODE}.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
    -out ${NODE}.crt -days 365 -sha256
done

rm -f *.csr *.ext *.srl
chmod 600 *.key
echo "mTLS certificates generated successfully in certs/"
