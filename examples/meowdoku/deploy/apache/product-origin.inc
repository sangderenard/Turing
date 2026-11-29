# Include inside the owner's separate TLS product VirtualHost only. It contacts
# this machine's stable Meowdoku backend directly. No site-nav output filter,
# signed-in site proxy, balancer cookie, static document root, or dev route.
# Define SPEAKTOME_PRODUCT_UPSTREAM before the Include (no trailing slash).
ProxyRequests Off
ProxyPreserveHost On
ProxyAddHeaders Off
RequestHeader unset Cookie
RequestHeader unset Authorization
RequestHeader unset Proxy-Authorization
Header onsuccess unset Set-Cookie
Header always unset Set-Cookie

<Location "/">
    Require all denied
</Location>
<LocationMatch "^/(?:p/[0-9a-f]{32}/|site/programs/[a-z0-9-]+/versions/[A-Za-z0-9._-]+/)">
    Require method GET
</LocationMatch>

ProxyPass "/p/" "${SPEAKTOME_PRODUCT_UPSTREAM}/p/"
ProxyPass "/site/programs/" "${SPEAKTOME_PRODUCT_UPSTREAM}/site/programs/"

# The stable server checks the release stage and the file inventory. This
# origin permits the product's local scripts, workers and assets. It has no
# site API. Apply the policy to direct navigation as well as embedded pages.
Header onsuccess unset Content-Security-Policy
Header always set Content-Security-Policy "sandbox allow-scripts allow-pointer-lock; default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; media-src 'self' data: blob:; font-src 'self' data:; worker-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'none'"
Header always set Referrer-Policy "no-referrer"
Header always set X-Content-Type-Options "nosniff"
