#!/bin/bash

# SSL Certificate Setup for DuckDNS with Let's Encrypt
# Run this script on your VM

set -e

DOMAIN="myspeechapp.duckdns.org"
EMAIL="konara2021@gmail.com"  # Change this!

#echo "🔒 Setting up SSL certificates for $DOMAIN"

# Step 1: Stop existing containers
echo "⏹️ Stopping containers..."
cd /path/to/speech-app  # Change this to your actual path
docker-compose down

# Step 2: Create temporary nginx config for certificate generation
echo "📝 Creating temporary nginx config..."
cat > nginx/temp-ssl.conf << 'EOF'
server {
    listen 80;
    server_name myspeechapp.duckdns.org;
    
    location /.well-known/acme-challenge/ {
        root /var/www/certbot;
    }
    
    location / {
        return 200 'Certbot verification server';
        add_header Content-Type text/plain;
    }
}
EOF

# Step 3: Update docker-compose for certificate generation
cat > docker-compose-certbot.yml << 'EOF'
services:
  frontend:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx/temp-ssl.conf:/etc/nginx/conf.d/default.conf:ro
      - /var/www/certbot:/var/www/certbot:rw
      - /etc/letsencrypt:/etc/letsencrypt:rw
    networks:
      - app-network

  certbot:
    image: certbot/certbot
    volumes:
      - /var/www/certbot:/var/www/certbot:rw
      - /etc/letsencrypt:/etc/letsencrypt:rw
    command: certonly --webroot --webroot-path=/var/www/certbot --email $EMAIL --agree-tos --no-eff-email -d $DOMAIN

networks:
  app-network:
    driver: bridge
EOF

# Step 4: Start temporary nginx
echo "🚀 Starting temporary nginx..."
docker-compose -f docker-compose-certbot.yml up -d frontend

# Wait for nginx to be ready
sleep 5
 Step 5: Generate certificates
#echo "🔐 Generating SSL certificates..."
docker-compose -f docker-compose-certbot.yml run --rm certbot

# Step 6: Verify certificates
if [ -f "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" ]; then
    echo "✅ Certificates generated successfully!"
    ls -la /etc/letsencrypt/live/$DOMAIN/
else
    echo "❌ Certificate generation failed!"
    exit 1
fi

# Step 7: Stop temporary setup
echo "⏹️ Stopping temporary containers..."
docker-compose -f docker-compose-certbot.yml down

# Step 8: Start your app with SSL
echo "🚀 Starting your app with SSL..."
docker-compose up -d

echo ""
echo "✅ SSL setup complete!"
echo "🌐 Your app should now be accessible at: https://$DOMAIN"
echo ""
echo "📝 Certificate will auto-renew. To manually renew:"
echo "   docker-compose run --rm certbot renew"
