"""FastAPI endpoints exposing the Odoo sales workflow."""

import base64
import os
from datetime import datetime, timezone
import ssl
import xmlrpc.client

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import Response
from pydantic import BaseModel

try:
    import certifi
except ImportError as exc:  # pragma: no cover - documented dependency
    raise ImportError("Missing dependency 'certifi'. Install it with 'pip install certifi'.") from exc


# ---------------------------------------------------------------------------
# Odoo connection setup
# ---------------------------------------------------------------------------
# Credentials are read from the environment (see .env.example); never hard-code them.
URL = os.getenv("ODOO_URL", "https://your-instance.odoo.com")
DB = os.getenv("ODOO_DB", "your-database")
USER = os.getenv("ODOO_USER", "")
PW = os.getenv("ODOO_PASSWORD", "")
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def connect_odoo(hosturl: str, db: str, user: str, pw: str):
    """Authenticate against Odoo and return (uid, common) proxy."""
    common = xmlrpc.client.ServerProxy(
        f"{hosturl}/xmlrpc/2/common",
        context=SSL_CONTEXT,
        allow_none=True,
    )
    uid = common.authenticate(db, user, pw, {})
    if not uid:
        raise ConnectionError("Invalid Odoo credentials")
    return uid, common


UID, _COMMON = connect_odoo(URL, DB, USER, PW)



class ShippingMethodRequest(BaseModel):
    shipping_method: str  # "home_delivery" ou "pickup"


class DeliveryDateRequest(BaseModel):
    order_id: int
    delivery_date: str  # Format: DD/MM/YYYY (ex: "05/12/2025") or YYYY-MM-DD (ex: "2025-12-05")


# Enhanced Quotation Models (multi-vehicle with individual services)
class ServiceLine(BaseModel):
    """Service à appliquer à un ou plusieurs véhicules."""
    service_id: int
    apply_to_quantity: int = 1  # À combien de véhicules appliquer ce service
    
    @property
    def __pydantic_validator__(self):
        if self.apply_to_quantity <= 0:
            raise ValueError('apply_to_quantity must be positive')
        return self


class VehicleLine(BaseModel):
    """Ligne de véhicule avec ses services associés."""
    vehicle_id: int
    quantity: int = 1
    services: list[ServiceLine] = []
    
    @property
    def __pydantic_validator__(self):
        if self.quantity <= 0:
            raise ValueError('quantity must be positive')
        # Vérifier que apply_to_quantity ne dépasse pas la quantité de véhicules
        for service in self.services:
            if service.apply_to_quantity > self.quantity:
                raise ValueError(
                    f'Service apply_to_quantity ({service.apply_to_quantity}) '
                    f'cannot exceed vehicle quantity ({self.quantity})'
                )
        return self


class QuotationRequest(BaseModel):
    """Requête de création de quotation avec structure améliorée."""
    customer_id: int
    vehicle_lines: list[VehicleLine]
    
    @property
    def __pydantic_validator__(self):
        if not self.vehicle_lines:
            raise ValueError('At least one vehicle line is required')
        return self


app = FastAPI()


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def _models():
    return xmlrpc.client.ServerProxy(
        f"{URL}/xmlrpc/2/object",
        context=SSL_CONTEXT,
        allow_none=True,
    )


def _success(message: str, data: object | None = None):
    payload = {"status": "success", "message": message}
    if data is not None:
        payload["data"] = data
    return payload


def _http_error(status_code: int, message: str) -> None:
    raise HTTPException(status_code=status_code, detail={"status": "error", "message": message})

def _nodered_response(status_type: str, message: str, data=None, notification: str = None):
    """
    Format standardisé pour Node-RED.
    
    Args:
        status_type: "success", "error", "warning"
        message: Message technique
        data: Données (optionnel)
        notification: Message pour ui_notification (optionnel)
    """
    response = {
        "status": status_type,
        "message": message,
    }
    
    if data is not None:
        response["data"] = data
    
    if notification:
        response["notification"] = notification
    elif status_type == "success":
        response["notification"] = f"✓ {message}"
    elif status_type == "error":
        response["notification"] = f"✗ {message}"
    elif status_type == "warning":
        response["notification"] = f"⚠ {message}"
    
    return response


def _ensure_positive(value: int | float, name: str) -> None:
    if value <= 0:
        _http_error(status.HTTP_400_BAD_REQUEST, f"{name} must be a positive value")



def _fetch_single_record(models_proxy, model: str, record_id: int, *, fields: list[str], not_found_detail: str):
    try:
        records = models_proxy.execute_kw(
            DB,
            UID,
            PW,
            model,
            "read",
            [[record_id]],
            {"fields": fields},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while reading {model}: {fault_string}")
    except Exception as err:  # pragma: no cover - network failure
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while reading {model}: {err}")

    if not records:
        _http_error(status.HTTP_404_NOT_FOUND, not_found_detail)

    return records[0] or {}


def _extract_portal_path(action) -> str | None:
    if isinstance(action, dict):
        for key in ("url", "target", "portal_url", "access_url"):
            value = action.get(key)
            if isinstance(value, str) and value:
                return value
    elif isinstance(action, str):
        return action
    elif isinstance(action, list) and action:
        first = action[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return _extract_portal_path(first)
    return None


def _build_portal_url(path: str) -> str:
    cleaned = (path or "").strip()
    if not cleaned:
        return ""
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    base_url = URL.rstrip("/")
    return f"{base_url}/{cleaned.lstrip('/')}"


def _resolve_portal_url(
    models_proxy,
    *,
    model: str,
    record_id: int,
    candidate_methods: list[str],
    fallback_paths: list[str],
    error_label: str,
) -> str:
    for method_name in candidate_methods:
        try:
            action = models_proxy.execute_kw(
                DB,
                UID,
                PW,
                model,
                method_name,
                [[record_id]],
            )
        except xmlrpc.client.Fault as fault:
            fault_string = getattr(fault, "faultString", str(fault))
            if "does not exist" in fault_string.lower():
                continue
            _http_error(
                status.HTTP_502_BAD_GATEWAY,
                f"Odoo error while preparing {error_label}: {fault_string}",
            )
        except Exception:
            continue

        portal_path = _extract_portal_path(action)
        if portal_path:
            return _build_portal_url(portal_path)

    for path in fallback_paths:
        if isinstance(path, str) and path.strip():
            return _build_portal_url(path)

    _http_error(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        f"Odoo did not return a portal link for {error_label}",
    )


# ---------------------------------------------------------------------------
# Phase 1 – Setup and References
# ---------------------------------------------------------------------------
@app.get("/get-status", tags=["System"])
def get_status():
    """Return the current Odoo connection status."""
    try:
        uid, common = connect_odoo(URL, DB, USER, PW)
        version = common.version()
    except Exception as err:  # pragma: no cover - network failure
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo connection failed: {err}")

    info = {
        "user_id": uid,
        "database": DB,
        "server_version": version.get("server_version"),
    }
    return _success("Odoo instance reachable", info)



@app.get("/customers/list", tags=["Customers"])
def list_customers(format: str = "standard", customer_type: str = "all"):
    """
    List customers available for sales documents.
    
    Args:
        format: "standard" (default) or "nodered" 
        customer_type: "all", "individual", "company"
    """
    models = _models()
    
    # Validation du customer_type
    valid_types = {"all", "individual", "company"}
    customer_type = customer_type.lower().strip()
    
    if customer_type not in valid_types:
        if format == "nodered":
            return _nodered_response(
                "error",
                f"Invalid customer_type: '{customer_type}'",
                notification="✗ Invalid type. Use 'all', 'individual' or 'company'"
            )
        _http_error(status.HTTP_400_BAD_REQUEST, "customer_type must be 'all', 'individual' or 'company'")
    
    # Appel Odoo
    try:
        records = models.execute_kw(
            DB,
            UID,
            PW,
            "res.partner",
            "search_read",
            [[("customer_rank", ">", 0)]],
            {"fields": ["id", "name", "is_company", "email", "phone", "city", "country_id"]},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        if format == "nodered":
            return _nodered_response("error", f"Odoo error: {fault_string}")
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing customers: {fault_string}")
    except Exception as err:
        if format == "nodered":
            return _nodered_response("error", str(err))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing customers: {err}")

    # Transformation des données
    customers = []
    for record in records:
        customer_type_record = "company" if record.get("is_company") else "individual"
        
        # Filtrage selon le type demandé
        if customer_type != "all" and customer_type_record != customer_type:
            continue
        
        # Extraction du nom du pays
        country_id = record.get("country_id")
        country_name = country_id[1] if country_id and isinstance(country_id, list) else ""
        
        customers.append({
            "id": record.get("id"),
            "name": record.get("name"),
            "customer_type": customer_type_record,
            "email": record.get("email") or "",
            "phone": record.get("phone") or "",
            "city": record.get("city") or "",
            "country": country_name
        })

    # Format pour Node-RED
    if format == "nodered":
        if not customers:
            return _nodered_response(
                "warning",
                f"No customers found (filter: {customer_type})",
                data=[]
            )
        
        # Retourner directement le tableau pour ui_table
        return customers
    
    # Format standard (avec wrapper)
    return _success("Customers retrieved", {"customers": customers})



@app.get("/customers/by-type/{customer_type}", tags=["Customers"])
def list_customers_by_type(customer_type: str, format: str = "standard"):
    """List customers filtered by type (individual or company)."""
    valid_types = {"individual", "company"}
    if customer_type not in valid_types:
        _http_error(status.HTTP_400_BAD_REQUEST, "customer_type must be 'individual' or 'company'")

    models = _models()
    try:
        records = models.execute_kw(
            DB,
            UID,
            PW,
            "res.partner",
            "search_read",
            [[("customer_rank", ">", 0)]],
            {"fields": ["id", "name", "is_company"]},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing customers: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing customers: {err}")

    customers = []
    for record in records:
        customer_type_record = "company" if record.get("is_company") else "individual"
        if customer_type_record == customer_type:
            customers.append(
                {
                    "id": record.get("id"),
                    "name": record.get("name"),
                    "customer_type": customer_type_record,
                }
            )

    # Format pour Node-RED (direct table)
    if format == "nodered":
        # Retourner directement le tableau pour ui_table
        return customers
    
    # Format standard (avec wrapper)
    return _success(f"Customers of type '{customer_type}' retrieved", {"customers": customers})


@app.get("/products/list", tags=["Products"])
def list_products(format: str = "standard", filter_cars: bool = True, filter_services: bool = False):
    """
    List salable products.
    
    Args:
        format: "standard" or "nodered"
        filter_cars: If True, include cars (default_code starts with CAR-)
        filter_services: If True, include services (default_code starts with SRV-)
    """
    models = _models()
    try:
        records = models.execute_kw(
            DB,
            UID,
            PW,
            "product.product",
            "search_read",
            [[]],
            {"fields": ["id", "name", "default_code", "list_price", "categ_id", "type"]},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        if format == "nodered":
            return {"status": "error", "message": f"Odoo error: {fault_string}"}
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing products: {fault_string}")
    except Exception as err:
        if format == "nodered":
            return {"status": "error", "message": str(err)}
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing products: {err}")

    products = []
    for record in records:
        default_code = record.get("default_code", "")
        
        # Filtrage selon le type demandé
        is_car = default_code.startswith("CAR-") if default_code else False
        is_service = default_code.startswith("SERV-") if default_code else False
        
        # Déterminer si le produit doit être inclus
        if filter_cars and filter_services:
            # Les deux filtres actifs → inclure véhicules OU services
            include = is_car or is_service
        elif filter_cars and not filter_services:
            # Seulement véhicules
            include = is_car
        elif not filter_cars and filter_services:
            # Seulement services
            include = is_service
        else:
            # Aucun filtre actif → ne rien inclure
            include = False
        
        if not include:
            continue
        
        # Extraction de la catégorie
        categ = record.get("categ_id")
        categ_name = categ[1] if (categ and len(categ) > 1) else ""
        
        products.append({
            "id": record.get("id"),
            "name": record.get("name"),
            "code": default_code,
            "price": record.get("list_price", 0),
            "category": categ_name,
            "type": record.get("type", "product")
        })

    # Format pour Node-RED
    if format == "nodered":
        if not products:
            return {"status": "warning", "message": "No products found", "data": []}
        
        # Format pour dropdowns avec prix formaté
        return [
            {
                "id": p["id"],
                "code": p["code"],
                "name": p["name"],
                "price": p["price"],
                "price_formatted": f"CHF {p['price']:,.0f}".replace(",", "'"),
                "category": p["category"],
                "display_label": f"{p['name']} - {p['code']} (CHF {p['price']:,.0f})".replace(",", "'")
            }
            for p in products
        ]
    
    # Format standard
    return _success("Products retrieved", {"products": products})


@app.get("/customers/{customer_id}", tags=["Customers"])
def get_customer(customer_id: int):
    """Retrieve a single customer details."""
    _ensure_positive(customer_id, "customer_id")
    models = _models()
    record = _fetch_single_record(
        models,
        "res.partner",
        customer_id,
        fields=["name", "email", "city", "country_id", "comment"],
        not_found_detail=f"Customer {customer_id} not found",
    )
    return _success("Customer retrieved", record)

# ---------------------------------------------------------------------------
# Phase 2 – Sales Process
# ---------------------------------------------------------------------------
from typing import Optional

@app.post("/saleorders/quotation", tags=["Quotations"])
def create_quotation(
    format: str = "standard",
    payload: QuotationRequest = None
):
    """
    Create a quotation with multiple vehicles and individual services.
    
    Allows:
    - Multiple vehicle models in one order
    - Individual services for specific vehicles
    - Service application to subset of vehicle quantity
    
    Example:
    {
      "customer_id": 89,
      "vehicle_lines": [
        {
          "vehicle_id": 184,
          "quantity": 2,
          "services": [{"service_id": 201, "apply_to_quantity": 1}]
        }
      ]
    }
    """
    
    # Validation
    if payload is None:
        error_msg = "Missing request body with customer_id and vehicle_lines"
        if format == "nodered":
            return {
                "status": "error",
                "message": error_msg,
                "notification": "✗ Missing parameters"
            }
        raise HTTPException(status_code=400, detail=error_msg)
    
    # Validate positive customer_id
    try:
        _ensure_positive(payload.customer_id, "customer_id")
    except HTTPException as e:
        if format == "nodered":
            return {"status": "error", "message": str(e.detail), "notification": "✗ Invalid customer_id"}
        raise
    
    if not payload.vehicle_lines:
        if format == "nodered":
            return {"status": "error", "message": "No vehicles selected", "notification": "✗ Please select at least one vehicle"}
        raise HTTPException(status_code=400, detail="vehicle_lines must contain at least one vehicle")

    # Validate all vehicle and service IDs
    for vehicle_line in payload.vehicle_lines:
        try:
            _ensure_positive(vehicle_line.vehicle_id, "vehicle_id")
            _ensure_positive(vehicle_line.quantity, "quantity")
            for service in vehicle_line.services:
                _ensure_positive(service.service_id, "service_id")
                _ensure_positive(service.apply_to_quantity, "apply_to_quantity")
                # Check service quantity doesn't exceed vehicle quantity
                if service.apply_to_quantity > vehicle_line.quantity:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Service quantity ({service.apply_to_quantity}) cannot exceed vehicle quantity ({vehicle_line.quantity})"
                    )
        except HTTPException as e:
            if format == "nodered":
                return {"status": "error", "message": str(e.detail), "notification": "✗ Invalid product or quantity"}
            raise

    models = _models()
    
    try:
        # Check customer exists
        customer_exists = models.execute_kw(
            DB, UID, PW,
            "res.partner",
            "search",
            [[("id", "=", payload.customer_id)]],
            {"limit": 1},
        )
        if not customer_exists:
            msg = f"Customer {payload.customer_id} not found"
            if format == "nodered":
                return {"status": "error", "message": msg, "notification": f"✗ {msg}"}
            raise HTTPException(status_code=404, detail=msg)

        # Collect all product IDs (vehicles + services)
        all_product_ids = []
        for vehicle_line in payload.vehicle_lines:
            all_product_ids.append(vehicle_line.vehicle_id)
            for service in vehicle_line.services:
                all_product_ids.append(service.service_id)
        
        # Check all products exist and get their details
        products_found = models.execute_kw(
            DB, UID, PW,
            "product.product",
            "search_read",
            [[("id", "in", all_product_ids)]],
            {"fields": ["id", "default_code", "name"]},
        )
        
        found_ids = {p["id"] for p in products_found}
        missing_ids = sorted(set(all_product_ids) - found_ids)
        if missing_ids:
            msg = f"Products not found: {', '.join(map(str, missing_ids))}"
            if format == "nodered":
                return {"status": "error", "message": msg, "notification": "✗ Products not found"}
            raise HTTPException(status_code=404, detail=msg)
        
        # Create product lookup dict
        product_dict = {p["id"]: p for p in products_found}
        
        # Validate product types (vehicles should be CAR-*, services should be SERV-*)
        for vehicle_line in payload.vehicle_lines:
            vehicle_code = product_dict.get(vehicle_line.vehicle_id, {}).get("default_code", "")
            if not vehicle_code.startswith("CAR-"):
                msg = f"Product {vehicle_line.vehicle_id} is not a vehicle (code: {vehicle_code})"
                if format == "nodered":
                    return {"status": "error", "message": msg, "notification": "✗ Invalid vehicle"}
                raise HTTPException(status_code=400, detail=msg)
            
            for service in vehicle_line.services:
                service_code = product_dict.get(service.service_id, {}).get("default_code", "")
                if not service_code.startswith("SERV-"):
                    msg = f"Product {service.service_id} is not a service (code: {service_code})"
                    if format == "nodered":
                        return {"status": "error", "message": msg, "notification": "✗ Invalid service"}
                    raise HTTPException(status_code=400, detail=msg)

        # Build order lines for Odoo
        order_line_entries = []
        line_details = []  # For response
        total_vehicles = 0
        total_services = 0
        
        for vehicle_line in payload.vehicle_lines:
            # Add vehicle line
            vehicle_name = product_dict[vehicle_line.vehicle_id]["name"]
            order_line_entries.append(
                (0, 0, {"product_id": vehicle_line.vehicle_id, "product_uom_qty": vehicle_line.quantity})
            )
            line_details.append({
                "product": vehicle_name,
                "quantity": vehicle_line.quantity,
                "type": "vehicle"
            })
            total_vehicles += vehicle_line.quantity
            
            # Add service lines
            for service in vehicle_line.services:
                service_name = product_dict[service.service_id]["name"]
                order_line_entries.append(
                    (0, 0, {"product_id": service.service_id, "product_uom_qty": service.apply_to_quantity})
                )
                line_details.append({
                    "product": service_name,
                    "quantity": service.apply_to_quantity,
                    "type": "service",
                    "for_vehicle": vehicle_name
                })
                total_services += service.apply_to_quantity

        # Create quotation
        quotation_id = models.execute_kw(
            DB, UID, PW,
            "sale.order",
            "create",
            [{"partner_id": payload.customer_id, "order_line": order_line_entries}],
        )
        
        # Get quotation info
        quotation_info = models.execute_kw(
            DB, UID, PW,
            "sale.order",
            "read",
            [[quotation_id]],
            {"fields": ["name", "state", "amount_total"]},
        )
        
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        if format == "nodered":
            return {"status": "error", "message": f"Odoo error: {fault_string}", "notification": "✗ Odoo error"}
        raise HTTPException(status_code=502, detail=f"Odoo error: {fault_string}")
        
    except Exception as err:
        if format == "nodered":
            return {"status": "error", "message": str(err), "notification": f"✗ Error: {err}"}
        raise HTTPException(status_code=502, detail=f"Error: {err}")

    info = quotation_info[0] if quotation_info else {}
    
    # Format Node-RED
    if format == "nodered":
        amount = info.get("amount_total", 0)
        order_name = info.get("name", "")
        amount_formatted = f"CHF {amount:,.0f}".replace(",", "'")
        
        return {
            "status": "success",
            "message": f"Quotation {order_name} created",
            "order_id": quotation_id,
            "order_name": order_name,
            "state": info.get("state"),
            "amount_total": amount,
            "amount_formatted": amount_formatted,
            "vehicle_count": total_vehicles,
            "service_count": total_services,
            "line_count": len(order_line_entries),
            "notification": f"✓ Quotation {order_name} created! {total_vehicles} vehicle(s), {total_services} service(s). Total: {amount_formatted}"
        }
    
    # Format standard
    return {
        "status": "success",
        "message": "Quotation created",
        "data": {
            "order_id": quotation_id,
            "name": info.get("name"),
            "state": info.get("state"),
            "amount_total": info.get("amount_total"),
            "vehicle_count": total_vehicles,
            "service_count": total_services,
            "line_count": len(order_line_entries),
            "line_details": line_details,
        }
    }


@app.post("/saleorders/{order_id}/cancel", tags=["Sales Orders"])
def cancel_sale_order(order_id: int):
    """Cancel a draft or confirmed sale order."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state"],
        not_found_detail=f"Sale order {order_id} not found",
    )

    state = order.get("state")
    if state == "cancel":
        return _success("Sale order already cancelled", {"order_id": order_id, "state": state})

    if state not in {"draft", "sent", "sale", "done"}:
        _http_error(status.HTTP_400_BAD_REQUEST, f"Sale order {order_id} cannot be cancelled from state '{state}'")

    try:
        models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order",
            "action_cancel",
            [[order_id]],
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while cancelling sale order: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while cancelling sale order: {err}")

    return _success("Sale order cancelled", {"order_id": order_id, "state": "cancel"})


@app.post("/saleorders/{order_id}/confirm", tags=["Sales Orders"])
def confirm_sale_order(order_id: int):
    """Confirm a quotation so it becomes a sale order."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    try:
        models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order",
            "action_confirm",
            [[order_id]],
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while confirming sale order: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while confirming sale order: {err}")

    return _success("Sale order confirmed", {"order_id": order_id})




@app.get("/saleorders/{customer_id}", tags=["Sales Orders"])
def list_customer_sale_orders(customer_id: int):
    """List sale orders belonging to a specific customer."""
    _ensure_positive(customer_id, "customer_id")
    models = _models()
    try:
        records = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order",
            "search_read",
            [[("partner_id", "=", customer_id)]],
            {"fields": ["id", "name", "state", "amount_total", "create_date"]},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing sale orders: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing sale orders: {err}")

    return _success("Sale orders retrieved", {"orders": records})


# ---------------------------------------------------------------------------
# Phase 3 – Delivery Management
# ---------------------------------------------------------------------------
@app.post("/saleorders/{order_id}/shipping-method", tags=["Delivery"])
def set_shipping_method(order_id: int, payload: ShippingMethodRequest):
    """Add or update shipping method for a sale order (home_delivery or pickup)."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    
    # Valider le choix
    valid_methods = {"home_delivery", "pickup"}
    method_choice = payload.shipping_method.lower()
    
    if method_choice not in valid_methods:
        _http_error(
            status.HTTP_400_BAD_REQUEST,
            f"Invalid shipping method. Must be 'home_delivery' or 'pickup', got '{payload.shipping_method}'"
        )
    
    # Mapper le choix vers le nom du carrier dans Odoo
    carrier_name_map = {
        "home_delivery": "Home Delivery",
        "pickup": "Pick-Up"
    }
    carrier_name = carrier_name_map[method_choice]
    
    # Vérifier que la commande existe et récupérer le shipping_weight
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state", "carrier_id", "amount_total", "shipping_weight"],
        not_found_detail=f"Sale order {order_id} not found",
    )
    
    # Récupérer le poids de la commande (en kg)
    shipping_weight = order.get("shipping_weight", 0.0)

    
    # Chercher le carrier par nom
    try:
        carrier_ids = models.execute_kw(
            DB,
            UID,
            PW,
            "delivery.carrier",
            "search",
            [[("name", "=", carrier_name)]],
            {"limit": 1},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while searching carrier: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while searching carrier: {err}")
    
    if not carrier_ids:
        _http_error(
            status.HTTP_404_NOT_FOUND,
            f"Carrier '{carrier_name}' not found in Odoo. Please create it first in Inventory → Configuration → Delivery → Shipping Methods"
        )
    
    carrier_id = carrier_ids[0]
    
    # Récupérer les infos du carrier

    carrier = _fetch_single_record(
        models,
        "delivery.carrier",
        carrier_id,
        fields=["id", "name", "fixed_price", "delivery_type", "product_id"],
        not_found_detail=f"Delivery carrier {carrier_id} not found",
    )
    
    # Vérifier que le carrier a un produit associé
    carrier_product = carrier.get("product_id")
    if not carrier_product:
        _http_error(
            status.HTTP_400_BAD_REQUEST,
            f"Carrier '{carrier.get('name')}' has no product configured. Please configure it in Odoo first."
        )
    
    carrier_product_id = carrier_product[0] if isinstance(carrier_product, list) else carrier_product
    
    # Mettre à jour le carrier de la commande
    try:
        models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order",
            "write",
            [[order_id], {"carrier_id": carrier_id}],
        )
        
        # Supprimer les anciennes lignes de livraison
        existing_delivery_lines = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order.line",
            "search",
            [["&", ("order_id", "=", order_id), ("is_delivery", "=", True)]],
        )
        
        if existing_delivery_lines:
            models.execute_kw(
                DB,
                UID,
                PW,
                "sale.order.line",
                "unlink",
                [existing_delivery_lines],
            )
        
        # Calculer le prix de livraison selon les règles du carrier
        # Pour "Based on Rules": CHF 800 (fixed) + (weight × CHF 1.00)
        shipping_price = carrier.get("fixed_price", 0.0)
        
        # Si c'est "Home Delivery" avec règles de poids
        if method_choice == "home_delivery" and shipping_weight > 0:
            # Règle: CHF 800 + (poids × CHF 1.00)
            base_price = 800.0
            price_per_kg = 1.0
            shipping_price = base_price + (shipping_weight * price_per_kg)
        
        models.execute_kw(

            DB,
            UID,
            PW,
            "sale.order.line",
            "create",
            [{
                "order_id": order_id,
                "product_id": carrier_product_id,
                "product_uom_qty": 1.0,
                "price_unit": shipping_price,
                "is_delivery": True,
                "name": f"Delivery: {carrier.get('name')}",
            }],
        )
        
        # Récupérer la commande mise à jour
        updated_order = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order",
            "read",
            [[order_id]],
            {"fields": ["amount_total", "carrier_id"]},
        )
        
        calculated_price = shipping_price
        
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while setting shipping method: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while setting shipping method: {err}")






    
    order_data = updated_order[0] if updated_order else {}
    
    # Utiliser le prix calculé par le wizard
    shipping_cost = calculated_price
    
    data = {
        "order_id": order_id,
        "shipping_method": method_choice,
        "carrier_id": carrier_id,
        "carrier_name": carrier.get("name"),
        "shipping_cost": shipping_cost,
        "total_amount": order_data.get("amount_total", order.get("amount_total")),
    }
    return _success("Shipping method added", data)





@app.post("/saleorders/delivery-date", tags=["Delivery"])
def set_delivery_date(payload: DeliveryDateRequest):
    """Set delivery date for a sale order.
    
    Accepts:
    - DD/MM/YYYY (ex: "05/12/2025")
    - YYYY-MM-DD (ex: "2025-12-05")
    """
    order_id = payload.order_id
    _ensure_positive(order_id, "order_id")
    models = _models()

    # Vérifier que la commande existe
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state"],
        not_found_detail=f"Sale order {order_id} not found",
    )

    raw_date = (payload.delivery_date or "").strip()

    # 1) Essayer format HTML date: YYYY-MM-DD
    delivery_datetime = None
    try:
        if "-" in raw_date and len(raw_date.split("-")) == 3:
            # ex: 2025-12-14
            dt = datetime.strptime(raw_date, "%Y-%m-%d")
            delivery_datetime = datetime(dt.year, dt.month, dt.day, 10, 0, 0)
    except ValueError:
        delivery_datetime = None

    # 2) Sinon, essayer format DD/MM/YYYY
    if delivery_datetime is None:
        try:
            parts = raw_date.split("/")
            if len(parts) != 3:
                _http_error(
                    status.HTTP_400_BAD_REQUEST,
                    "Invalid date format. Expected DD/MM/YYYY (ex: 05/12/2025) "
                    "or YYYY-MM-DD (ex: 2025-12-05)"
                )
            day, month, year = parts
            delivery_datetime = datetime(int(year), int(month), int(day), 10, 0, 0)
        except ValueError as e:
            _http_error(
                status.HTTP_400_BAD_REQUEST,
                f"Invalid date format: {str(e)}. "
                "Expected DD/MM/YYYY or YYYY-MM-DD"
            )

    # Vérifier que la date est dans le futur
    if delivery_datetime <= datetime.now():
        _http_error(status.HTTP_400_BAD_REQUEST, "Delivery date must be in the future")

    # Convertir au format Odoo
    odoo_date_str = delivery_datetime.strftime("%Y-%m-%d %H:%M:%S")

    # Trouver le picking associé à cette commande
    try:
        picking_ids = models.execute_kw(
            DB,
            UID,
            PW,
            "stock.picking",
            "search",
            [["&", ("sale_id", "=", order_id),
              ("state", "in", ["draft", "assigned", "waiting", "confirmed"])]],
            {"limit": 1},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY,
                    f"Odoo error while searching delivery: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY,
                    f"Odoo error while searching delivery: {err}")

    if not picking_ids:
        _http_error(
            status.HTTP_404_NOT_FOUND,
            f"No delivery found for sale order {order_id}. Please confirm the order first.",
        )

    picking_id = picking_ids[0]

    # Mettre à jour la scheduled_date du picking
    try:
        models.execute_kw(
            DB,
            UID,
            PW,
            "stock.picking",
            "write",
            [[picking_id], {"scheduled_date": odoo_date_str}],
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY,
                    f"Odoo error while updating delivery date: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY,
                    f"Odoo error while updating delivery date: {err}")

    data = {
        "order_id": order_id,
        "delivery_date": raw_date,
        "scheduled_date_odoo": odoo_date_str,
        "picking_id": picking_id,
    }
    return _success("Delivery date updated", data)


@app.get("/saleorders/{order_id}/delivery-summary", tags=["Delivery"])
def get_delivery_summary(order_id: int):
    """Get delivery summary for a sale order."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    
    # Récupérer les infos de la commande
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state", "carrier_id", "amount_total", "amount_untaxed"],
        not_found_detail=f"Sale order {order_id} not found",
    )
    
    # Récupérer le nom du carrier et le prix de livraison
    carrier_name = None
    shipping_cost = 0.0
    
    carrier_data = order.get("carrier_id")
    if carrier_data:
        carrier_id = carrier_data[0] if isinstance(carrier_data, list) else carrier_data
        try:
            carrier = models.execute_kw(
                DB,
                UID,
                PW,
                "delivery.carrier",
                "read",
                [[carrier_id]],
                {"fields": ["name"]},
            )
            if carrier:
                carrier_name = carrier[0].get("name")
        except Exception:
            pass  # Si erreur, on laisse carrier_name à None
    
    # Récupérer le prix réel de la ligne de livraison (calculé selon le poids)
    try:
        delivery_lines = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.order.line",
            "search_read",
            [["&", ("order_id", "=", order_id), ("is_delivery", "=", True)]],
            {"fields": ["price_unit", "price_subtotal", "name"], "limit": 1},
        )
        if delivery_lines:
            # Utiliser price_subtotal qui inclut la quantité
            shipping_cost = delivery_lines[0].get("price_subtotal", 0.0)
            # Si carrier_name n'a pas été trouvé, utiliser le nom de la ligne
            if not carrier_name:
                line_name = delivery_lines[0].get("name", "")
                # Extraire le nom après "Delivery: " si présent
                if "Delivery: " in line_name:
                    carrier_name = line_name.replace("Delivery: ", "")
                else:
                    carrier_name = line_name
    except Exception:
        pass  # Si erreur, shipping_cost reste à 0.0


    
    # Chercher le picking associé
    delivery_date = None
    delivery_status = None
    picking_name = None
    
    try:
        pickings = models.execute_kw(
            DB,
            UID,
            PW,
            "stock.picking",
            "search_read",
            [["sale_id", "=", order_id]],
            {"fields": ["name", "scheduled_date", "state"], "limit": 1},
        )
        if pickings:
            picking = pickings[0]
            picking_name = picking.get("name")
            delivery_status = picking.get("state")
            
            # Convertir scheduled_date au format DD/MM/YYYY
            scheduled_date_str = picking.get("scheduled_date")
            if scheduled_date_str:
                try:
                    # Format Odoo: "2025-12-04 15:40:24"
                    dt = datetime.strptime(scheduled_date_str, "%Y-%m-%d %H:%M:%S")
                    delivery_date = dt.strftime("%d/%m/%Y")
                except ValueError:
                    delivery_date = scheduled_date_str  # Fallback
    except Exception:
        pass  # Si erreur, on laisse les valeurs à None
    
    data = {
        "order_id": order_id,
        "order_name": order.get("name"),
        "order_state": order.get("state"),
        "shipping_method": carrier_name,
        "shipping_cost": shipping_cost,
        "delivery_date": delivery_date,
        "delivery_status": delivery_status,
        "picking_name": picking_name,
        "subtotal": order.get("amount_untaxed", 0.0),
        "total_with_shipping": order.get("amount_total", 0.0),
    }
    return _success("Delivery summary retrieved", data)



# ---------------------------------------------------------------------------
# Phase 4 – Invoicing
# ---------------------------------------------------------------------------
@app.post("/saleorders/{order_id}/invoice", status_code=status.HTTP_201_CREATED, tags=["Invoicing"])
def create_invoice(order_id: int):
    """Create and post a customer invoice for a confirmed sale order."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state"],
        not_found_detail=f"Sale order {order_id} not found",
    )

    if order.get("state") != "sale":
        _http_error(
            status.HTTP_400_BAD_REQUEST,
            f"Sale order {order_id} must be confirmed (state 'sale') before invoicing",
        )

    try:
        wizard_id = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.advance.payment.inv",
            "create",
            [
                {
                    "advance_payment_method": "delivered",
                    "sale_order_ids": [(6, 0, [order_id])],
                }
            ],
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while preparing invoice wizard: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while preparing invoice wizard: {err}")

    wizard_context = {
        "active_model": "sale.order",
        "active_id": order_id,
        "active_ids": [order_id],
        "default_move_type": "out_invoice",
        "open_invoices": False,
    }
    action_result = None
    marshal_warning = None

    try:
        action_result = models.execute_kw(
            DB,
            UID,
            PW,
            "sale.advance.payment.inv",
            "create_invoices",
            [[wizard_id]],
            {"context": wizard_context},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        if "cannot marshal none" in fault_string.lower():
            marshal_warning = fault_string
        else:
            _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while generating invoice: {fault_string}")
    except Exception as err:
        message = str(err)
        if "cannot marshal none" in message.lower():
            marshal_warning = message
        else:
            _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while generating invoice: {err}")

    def _coerce_ids(result) -> list[int]:
        if isinstance(result, list):
            return [int(item) for item in result if isinstance(item, int)]
        if isinstance(result, int):
            return [result]
        if isinstance(result, dict):
            for key in ("res_ids", "res_id"):
                value = result.get(key)
                if isinstance(value, list):
                    return [int(item) for item in value if isinstance(item, int)]
                if isinstance(value, int):
                    return [value]
        return []

    invoice_ids = _coerce_ids(action_result) if action_result else []
    if not invoice_ids:
        try:
            invoice_ids = models.execute_kw(
                DB,
                UID,
                PW,
                "account.move",
                "search",
                [[("invoice_origin", "=", order.get("name"))]],
                {"order": "create_date desc", "limit": 1},
            )
        except Exception as err:
            _http_error(
                status.HTTP_502_BAD_GATEWAY,
                f"Invoice created but could not be located: {err}",
            )

    if not invoice_ids:
        base_message = f"Odoo did not return an invoice for sale order {order_id}"
        if marshal_warning:
            base_message = f"{base_message}. Original message: {marshal_warning}"
        _http_error(status.HTTP_500_INTERNAL_SERVER_ERROR, base_message)

    invoice_id = int(invoice_ids[0])
    try:
        models.execute_kw(
            DB,
            UID,
            PW,
            "account.move",
            "action_post",
            [[invoice_id]],
        )
        invoice_data = models.execute_kw(
            DB,
            UID,
            PW,
            "account.move",
            "read",
            [[invoice_id]],
            {"fields": ["name", "amount_total", "state"]},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while posting invoice: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while posting invoice: {err}")

    invoice_record = invoice_data[0] if invoice_data else {}
    if invoice_record.get("state") != "posted":
        _http_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            f"Invoice {invoice_id} is in state '{invoice_record.get('state')}', expected 'posted'",
        )

    data = {
        "invoice_id": invoice_id,
        "invoice_number": invoice_record.get("name"),
        "amount_total": invoice_record.get("amount_total"),
        "state": invoice_record.get("state"),
    }
    return _success("Invoice created and posted", data)


@app.get("/invoices/list", tags=["Invoicing"])
def list_invoices():
    """List all customer invoices."""
    models = _models()
    try:
        records = models.execute_kw(
            DB,
            UID,
            PW,
            "account.move",
            "search_read",
            [[("move_type", "=", "out_invoice")]],
            {
                "fields": [
                    "id",
                    "name",
                    "state",
                    "amount_total",
                    "invoice_date",
                    "partner_id",
                    "invoice_origin",
                ],
                "order": "invoice_date desc",
            },
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing invoices: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while listing invoices: {err}")

    # Transform data for better readability
    invoices = []
    for record in records:
        partner = record.get("partner_id")
        customer_name = partner[1] if partner and isinstance(partner, list) else ""
        
        invoices.append({
            "id": record.get("id"),
            "invoice_number": record.get("name"),
            "state": record.get("state"),
            "amount_total": record.get("amount_total"),
            "invoice_date": record.get("invoice_date"),
            "customer_name": customer_name,
            "sale_order": record.get("invoice_origin"),
        })

    return _success("Invoices retrieved", {"invoices": invoices})


@app.get("/saleorders/{order_id}/invoice/pdf", tags=["Invoicing"])
def download_invoice_pdf(order_id: int):
    """Download the PDF file of a sale order's posted invoice."""
    _ensure_positive(order_id, "order_id")
    models = _models()
    
    # Vérifier que la commande existe
    order = _fetch_single_record(
        models,
        "sale.order",
        order_id,
        fields=["name", "state"],
        not_found_detail=f"Sale order {order_id} not found",
    )
    
    # Trouver la facture associée à cette commande
    try:
        invoice_ids = models.execute_kw(
            DB,
            UID,
            PW,
            "account.move",
            "search",
            [["&", ("invoice_origin", "=", order.get("name")), ("state", "=", "posted")]],
            {"limit": 1},
        )
    except xmlrpc.client.Fault as fault:
        fault_string = getattr(fault, "faultString", str(fault))
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while searching invoice: {fault_string}")
    except Exception as err:
        _http_error(status.HTTP_502_BAD_GATEWAY, f"Odoo error while searching invoice: {err}")
    
    if not invoice_ids:
        _http_error(
            status.HTTP_404_NOT_FOUND,
            f"No posted invoice found for sale order {order_id}",
        )
    
    invoice_id = invoice_ids[0]
    
    # Load invoice and verify it exists and is posted
    invoice = _fetch_single_record(
        models,
        "account.move",
        invoice_id,
        fields=["id", "name", "state"],
        not_found_detail=f"Invoice {invoice_id} not found",
    )
    
    invoice_state = invoice.get("state")
    if invoice_state != "posted":
        _http_error(
            status.HTTP_400_BAD_REQUEST,
            f"Invoice must be posted before downloading PDF. Current state: '{invoice_state}'",
        )
    
    invoice_number = invoice.get("name", f"invoice_{invoice_id}")
    
    # Use Odoo's HTTP API with session authentication
    import urllib.request
    import urllib.parse
    import json
    from http.cookiejar import CookieJar
    
    try:
        # Create cookie jar for session management
        cookie_jar = CookieJar()
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(cookie_jar),
            urllib.request.HTTPSHandler(context=SSL_CONTEXT)
        )
        
        # Step 1: Authenticate and get session cookie
        auth_url = f"{URL}/web/session/authenticate"
        auth_data = {
            "jsonrpc": "2.0",
            "params": {
                "db": DB,
                "login": USER,
                "password": PW,
            }
        }
        
        auth_request = urllib.request.Request(
            auth_url,
            data=json.dumps(auth_data).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        
        with opener.open(auth_request) as auth_response:
            auth_result = json.loads(auth_response.read().decode('utf-8'))
            if 'error' in auth_result:
                _http_error(
                    status.HTTP_502_BAD_GATEWAY,
                    f"Odoo authentication failed: {auth_result['error']}"
                )
        
        # Step 2: Download PDF using the authenticated session
        report_url = f"{URL}/report/pdf/account.report_invoice/{invoice_id}"
        pdf_request = urllib.request.Request(report_url)
        
        with opener.open(pdf_request) as pdf_response:
            pdf_bytes = pdf_response.read()
            
            # Check if we got HTML (login page) instead of PDF
            if pdf_bytes.startswith(b'<!DOCTYPE') or pdf_bytes.startswith(b'<html'):
                _http_error(
                    status.HTTP_502_BAD_GATEWAY,
                    "Received HTML instead of PDF - authentication may have failed"
                )
            
            # Verify it's a valid PDF
            if not pdf_bytes.startswith(b'%PDF'):
                _http_error(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "Odoo returned invalid PDF content"
                )
            
            if len(pdf_bytes) < 100:
                _http_error(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "Odoo returned empty PDF content"
                )
        
    except urllib.error.HTTPError as err:
        error_body = err.read().decode('utf-8', errors='ignore') if err.fp else ""
        if err.code == 404:
            _http_error(
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                f"Invoice report not found: {error_body[:200]}"
            )
        elif err.code == 401 or err.code == 403:
            _http_error(
                status.HTTP_502_BAD_GATEWAY,
                f"Authentication failed with Odoo: {error_body[:200]}"
            )
        else:
            _http_error(
                status.HTTP_502_BAD_GATEWAY,
                f"Odoo error ({err.code}): {error_body[:200]}"
            )
    except Exception as err:
        _http_error(
            status.HTTP_502_BAD_GATEWAY,
            f"Error downloading PDF: {str(err)}"
        )
    
    # Return PDF as downloadable file
    filename = f"invoice_{invoice_number}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Run the server
# Command to run: `fastapi dev my_odoo_api.py`