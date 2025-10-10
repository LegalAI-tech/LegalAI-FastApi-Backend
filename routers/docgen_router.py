from fastapi import APIRouter, HTTPException, status, Path as FastAPIPath
from pydantic import BaseModel, Field
import typing as t
import re

from services.docgen_service import (
    generate_document, 
    jinja_env,
    get_available_templates,
    get_template_variables,
    get_critical_fields
)
from utils.logger import logger

router = APIRouter()

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class DocGenRequest(BaseModel):
    """Request body for document generation."""
    template_name: str = Field(..., description="Template filename", examples=["legal_notice.j2"])
    data: t.Dict[str, t.Any] = Field(..., description="Template data")

class DocGenResponse(BaseModel):
    """Enhanced response with document and completion metadata."""
    document_content: str
    status: str = Field(..., description="complete/incomplete/error")
    template_used: str
    completion_percentage: int = Field(..., ge=0, le=100)
    total_fields: int
    fields_provided: int
    missing_fields: t.List[str] = []
    critical_fields_missing: t.List[str] = []
    ai_generated_fields: t.List[str] = []
    warning: t.Optional[str] = None

class TemplateListResponse(BaseModel):
    """List of available templates."""
    available_templates: t.List[str]
    total_count: int

class FieldSchema(BaseModel):
    """Schema for a template field."""
    name: str
    required: bool = True  # True = critical, False = optional
    field_type: str = "text"
    description: str = ""
    placeholder: str = ""

class TemplateSchemaResponse(BaseModel):
    """Template field requirements with critical/optional distinction."""
    template_name: str
    all_fields: t.List[FieldSchema]
    critical_fields: t.List[str]
    optional_fields: t.List[str]
    total_fields: int
    supports_auto_generation: bool = False

class TemplateInfo(BaseModel):
    """Template metadata."""
    name: str
    display_name: str
    description: str
    category: str
    icon: str = "📄"

class TemplateDetailResponse(BaseModel):
    """Complete template information."""
    template_info: TemplateInfo
    schema: TemplateSchemaResponse

# ============================================================================
# TEMPLATE METADATA - 14 LAWYER-FOCUSED TEMPLATES
# ============================================================================

TEMPLATE_METADATA = {
    # Court Documents (5 templates)
    'affidavit.j2': {
        'display_name': 'Affidavit',
        'description': 'Sworn statement of facts for court proceedings or official purposes',
        'category': 'Court Documents',
        'icon': '📜'
    },
    'vakalatnama.j2': {
        'display_name': 'Vakalatnama',
        'description': 'Power of attorney to advocate for legal representation in court',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    'written_statement.j2': {
        'display_name': 'Written Statement',
        'description': 'Defendant\'s reply to plaintiff\'s claims under Order VIII Rule 1 CPC',
        'category': 'Court Documents',
        'icon': '📋'
    },
    'bail_application.j2': {
        'display_name': 'Bail Application',
        'description': 'Application for anticipatory/regular bail under CrPC',
        'category': 'Court Documents',
        'icon': '🔓'
    },
    'writ_petition.j2': {
        'display_name': 'Writ Petition',
        'description': 'Constitutional remedy under Article 32/226 for fundamental rights violation',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    
    # Legal Notices (4 templates)
    'legal_notice.j2': {
        'display_name': 'Legal Notice - General',
        'description': 'Formal legal notice for breach of contract, payment defaults, or disputes',
        'category': 'Legal Notices',
        'icon': '📨'
    },
    'cheque_bounce_notice.j2': {
        'display_name': 'Cheque Bounce Notice (Section 138)',
        'description': 'Statutory notice under Section 138 of Negotiable Instruments Act',
        'category': 'Legal Notices',
        'icon': '💳'
    },
    'defamation_notice.j2': {
        'display_name': 'Defamation Notice',
        'description': 'Legal notice for defamation under Sections 499-500 IPC and civil law',
        'category': 'Legal Notices',
        'icon': '🗣️'
    },
    'consumer_complaint_notice.j2': {
        'display_name': 'Consumer Complaint Notice',
        'description': 'Pre-complaint notice under Consumer Protection Act, 2019',
        'category': 'Legal Notices',
        'icon': '🛡️'
    },
    
    # Legal Agreements (5 templates)
    'settlement_deed.j2': {
        'display_name': 'Settlement Agreement / Compromise Deed',
        'description': 'Legally binding settlement agreement for dispute resolution',
        'category': 'Legal Agreements',
        'icon': '🤝'
    },
    'power_of_attorney.j2': {
        'display_name': 'Power of Attorney',
        'description': 'Authorization to act on behalf for legal/financial matters',
        'category': 'Legal Agreements',
        'icon': '📝'
    },
    'contract_agreement.j2': {
        'display_name': 'Contract Agreement',
        'description': 'General contract agreement between parties (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '📑'
    },
    'loan_agreement.j2': {
        'display_name': 'Loan Agreement',
        'description': 'Loan agreement with repayment terms (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '💰'
    },
    'rent_agreement.j2': {
        'display_name': 'Rental/Lease Agreement',
        'description': 'Rental agreement for property (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '🏠'
    },
}

# ============================================================================
# COMPREHENSIVE FIELD TYPE INFERENCE
# ============================================================================

# ============================================================================
# COMPREHENSIVE FIELD TYPE INFERENCE - ALL 14 TEMPLATES COVERED
# Part 1: EXACT MATCH PATTERNS (~200 fields)
# ============================================================================

def infer_field_metadata(field_name: str) -> t.Dict[str, t.Any]:
    """
    Infer field type, description, and placeholder from field name.
    Complete coverage for all legal document fields across 14 templates.
    """
    field_lower = field_name.lower()
    
    # ========================================================================
    # EXACT MATCH PATTERNS - Core Fields
    # ========================================================================
    exact_patterns = {
        # ====================================================================
        # DATES (50+ date fields)
        # ====================================================================
        'date': ('date', 'Date', 'YYYY-MM-DD'),
        'dob': ('date', 'Date of Birth', 'YYYY-MM-DD'),
        'agreement_date': ('date', 'Agreement Date', 'YYYY-MM-DD'),
        'verification_date': ('date', 'Verification Date', 'YYYY-MM-DD'),
        'filing_date': ('date', 'Filing Date', 'YYYY-MM-DD'),
        'notice_date': ('date', 'Notice Date', 'YYYY-MM-DD'),
        'execution_date': ('date', 'Execution Date', 'YYYY-MM-DD'),
        'disbursement_date': ('date', 'Disbursement Date', 'YYYY-MM-DD'),
        'lease_start_date': ('date', 'Lease Start Date', 'YYYY-MM-DD'),
        'lease_end_date': ('date', 'Lease End Date', 'YYYY-MM-DD'),
        'commencement_date': ('date', 'Commencement Date', 'YYYY-MM-DD'),
        'termination_date': ('date', 'Termination Date', 'YYYY-MM-DD'),
        'arrest_date': ('date', 'Arrest Date', 'YYYY-MM-DD'),
        'fir_date': ('date', 'FIR Date', 'YYYY-MM-DD'),
        'cheque_date': ('date', 'Cheque Date', 'YYYY-MM-DD'),
        'dishonour_date': ('date', 'Dishonour Date', 'YYYY-MM-DD'),
        'presentation_date': ('date', 'Presentation Date', 'YYYY-MM-DD'),
        'defamation_date': ('date', 'Defamation Date', 'YYYY-MM-DD'),
        'transaction_date': ('date', 'Transaction Date', 'YYYY-MM-DD'),
        'impugned_order_date': ('date', 'Impugned Order Date', 'YYYY-MM-DD'),
        'notarization_date': ('date', 'Notarization Date', 'YYYY-MM-DD'),
        'notary_date': ('date', 'Notary Date', 'YYYY-MM-DD'),
        'poa_start_date': ('date', 'POA Start Date', 'YYYY-MM-DD'),
        'poa_end_date': ('date', 'POA End Date', 'YYYY-MM-DD'),
        'judicial_custody_date': ('date', 'Judicial Custody Date', 'YYYY-MM-DD'),
        'fir_knowledge_date': ('date', 'FIR Knowledge Date', 'YYYY-MM-DD'),
        'invoice_date': ('date', 'Invoice Date', 'YYYY-MM-DD'),
        'payment_date': ('date', 'Payment Date', 'YYYY-MM-DD'),
        'loan_date': ('date', 'Loan Date', 'YYYY-MM-DD'),
        'loan_agreement_date': ('date', 'Loan Agreement Date', 'YYYY-MM-DD'),
        'dishonour_information_date': ('date', 'Dishonour Information Date', 'YYYY-MM-DD'),
        'notice_expiry_date': ('date', 'Notice Expiry Date', 'YYYY-MM-DD'),
        'complaint_last_date': ('date', 'Complaint Last Date', 'YYYY-MM-DD'),
        'first_complaint_date': ('date', 'First Complaint Date', 'YYYY-MM-DD'),
        'second_complaint_date': ('date', 'Second Complaint Date', 'YYYY-MM-DD'),
        'first_installment_date': ('date', 'First Installment Date', 'YYYY-MM-DD'),
        'final_payment_date': ('date', 'Final Payment Date', 'YYYY-MM-DD'),
        'communication_date': ('date', 'Communication Date', 'YYYY-MM-DD'),
        'cause_of_action_date_1': ('date', 'Cause of Action Date 1', 'YYYY-MM-DD'),
        'cause_of_action_date_2': ('date', 'Cause of Action Date 2', 'YYYY-MM-DD'),
        'cause_of_action_date_3': ('date', 'Cause of Action Date 3', 'YYYY-MM-DD'),
        'alleged_cause_date': ('date', 'Alleged Cause Date', 'YYYY-MM-DD'),
        'suit_filing_date': ('date', 'Suit Filing Date', 'YYYY-MM-DD'),
        'written_statement_filing_date': ('date', 'Written Statement Filing Date', 'YYYY-MM-DD'),
        'previous_case_date': ('date', 'Previous Case Date', 'YYYY-MM-DD'),
        'interest_start_date': ('date', 'Interest Start Date', 'YYYY-MM-DD'),
        
        # ====================================================================
        # CONTACT INFORMATION (30+ fields)
        # ====================================================================
        'email': ('email', 'Email Address', 'example@email.com'),
        'phone': ('tel', 'Phone Number', '+91-XXXXXXXXXX'),
        'mobile': ('tel', 'Mobile Number', '+91-XXXXXXXXXX'),
        'contact': ('tel', 'Contact Number', '+91-XXXXXXXXXX'),
        'advocate_contact': ('tel', 'Advocate Contact', '+91-XXXXXXXXXX'),
        'advocate_email': ('email', 'Advocate Email', 'advocate@example.com'),
        'client_email': ('email', 'Client Email', 'client@example.com'),
        'complainant_email': ('email', 'Complainant Email', 'complainant@example.com'),
        'defamer_email': ('email', 'Defamer Email', 'defamer@example.com'),
        'payee_contact': ('tel', 'Payee Contact', '+91-XXXXXXXXXX'),
        'complainant_contact': ('tel', 'Complainant Contact', '+91-XXXXXXXXXX'),
        'party_a_advocate_contact': ('tel', 'Party A Advocate Contact', '+91-XXXXXXXXXX'),
        'party_b_advocate_contact': ('tel', 'Party B Advocate Contact', '+91-XXXXXXXXXX'),
        
        # ====================================================================
        # NUMBERS (40+ fields)
        # ====================================================================
        'age': ('number', 'Age (years)', '30'),
        'amount': ('number', 'Amount (₹)', '10000'),
        'pincode': ('number', 'PIN Code', '110001'),
        'year': ('number', 'Year', '2025'),
        'petition_year': ('number', 'Petition Year', '2025'),
        'case_year': ('number', 'Case Year', '2025'),
        'monthly_rent': ('number', 'Monthly Rent (₹)', '15000'),
        'security_deposit': ('number', 'Security Deposit (₹)', '30000'),
        'loan_amount': ('number', 'Loan Amount (₹)', '100000'),
        'cheque_amount': ('number', 'Cheque Amount (₹)', '50000'),
        'settlement_amount': ('number', 'Settlement Amount (₹)', '100000'),
        'compensation_amount': ('number', 'Compensation Amount (₹)', '50000'),
        'bail_amount': ('number', 'Bail Amount (₹)', '50000'),
        'contract_amount': ('number', 'Contract Amount (₹)', '100000'),
        'transaction_amount': ('number', 'Transaction Amount (₹)', '50000'),
        'interest_rate_percentage': ('number', 'Interest Rate (%)', '12'),
        'penal_interest_rate': ('number', 'Penal Interest Rate (%)', '18'),
        'interest_rate': ('number', 'Interest Rate (%)', '18'),
        'interest_rate_claimed': ('number', 'Interest Rate Claimed (%)', '18'),
        'number_of_installments': ('number', 'Number of Installments', '12'),
        'number_of_sureties': ('number', 'Number of Sureties', '2'),
        'lease_period_months': ('number', 'Lease Period (months)', '11'),
        'termination_notice_months': ('number', 'Termination Notice (months)', '2'),
        'termination_notice_days': ('number', 'Termination Notice (days)', '30'),
        'days_in_custody': ('number', 'Days in Custody', '30'),
        'grace_period_days': ('number', 'Grace Period (days)', '7'),
        'resolution_period_days': ('number', 'Resolution Period (days)', '15'),
        'notice_period': ('number', 'Notice Period (days)', '15'),
        'notice_days': ('number', 'Notice Days', '15'),
        'reply_period': ('number', 'Reply Period (days)', '7'),
        'apology_period': ('number', 'Apology Period (days)', '7'),
        'removal_period': ('number', 'Removal Period (hours)', '24'),
        'mediation_response_period': ('number', 'Mediation Response Period (days)', '7'),
        'notice_period_for_default': ('number', 'Notice Period for Default (days)', '15'),
        'interest_on_default': ('number', 'Interest on Default (%)', '24'),
        'days_difference': ('number', 'Days Difference', '20'),
        'police_custody_days': ('number', 'Police Custody Days', '3'),
        'judicial_custody_days': ('number', 'Judicial Custody Days', '30'),
        'approximate_views': ('number', 'Approximate Views', '10000'),
        'affected_persons_count': ('number', 'Affected Persons Count', '1000'),
        'delay_period': ('number', 'Delay Period (days)', '30'),
        'first_installment_amount': ('number', 'First Installment Amount (₹)', '10000'),
        'subsequent_installment_amount': ('number', 'Subsequent Installment Amount (₹)', '10000'),
        'debt_amount': ('number', 'Debt Amount (₹)', '100000'),
        'interest_amount': ('number', 'Interest Amount (₹)', '5000'),
        'bank_charges': ('number', 'Bank Charges (₹)', '500'),
        'legal_charges': ('number', 'Legal Charges (₹)', '10000'),
        'total_amount_payable': ('number', 'Total Amount Payable (₹)', '115500'),
        'reputation_damage': ('number', 'Reputation Damage (₹)', '200000'),
        'mental_agony_amount': ('number', 'Mental Agony Amount (₹)', '100000'),
        'professional_loss_amount': ('number', 'Professional Loss Amount (₹)', '50000'),
        'business_loss_amount': ('number', 'Business Loss Amount (₹)', '100000'),
        'legal_costs': ('number', 'Legal Costs (₹)', '25000'),
        'financial_loss': ('number', 'Financial Loss (₹)', '50000'),
        'medical_expenses': ('number', 'Medical Expenses (₹)', '10000'),
        'time_loss_amount': ('number', 'Time Loss Amount (₹)', '20000'),
        'other_losses': ('number', 'Other Losses (₹)', '10000'),
        'total_loss_amount': ('number', 'Total Loss Amount (₹)', '100000'),
        'compensation_claimed': ('number', 'Compensation Claimed (₹)', '150000'),
        'refund_amount': ('number', 'Refund Amount (₹)', '50000'),
        'mental_agony_compensation': ('number', 'Mental Agony Compensation (₹)', '50000'),
        'litigation_costs': ('number', 'Litigation Costs (₹)', '25000'),
        'counterclaim_amount': ('number', 'Counter-Claim Amount (₹)', '100000'),
        'total_paragraphs': ('number', 'Total Paragraphs', '15'),
        'party_a_age': ('number', 'Party A Age', '45'),
        'party_b_age': ('number', 'Party B Age', '40'),
        
        # ====================================================================
        # TEXT FIELDS - IDENTIFIERS (50+ fields)
        # ====================================================================
        'enrollment_no': ('text', 'Enrollment Number', 'D/12345/2020'),
        'advocate_enrollment_no': ('text', 'Advocate Enrollment No', 'D/12345/2020'),
        'case_number': ('text', 'Case Number', '123/2025'),
        'suit_number': ('text', 'Suit Number', '456/2025'),
        'fir_number': ('text', 'FIR Number', '123/2025'),
        'cheque_number': ('text', 'Cheque Number', '123456'),
        'reference_number': ('text', 'Reference Number', 'REF/2025/001'),
        'invoice_number': ('text', 'Invoice Number', 'INV/2025/001'),
        'return_memo_number': ('text', 'Return Memo Number', 'RM/123456'),
        'deposit_slip_number': ('text', 'Deposit Slip Number', 'DS/123456'),
        'account_number': ('text', 'Account Number', '1234567890'),
        'micr_code': ('text', 'MICR Code', '110002001'),
        'ifsc_code': ('text', 'IFSC Code', 'SBIN0001234'),
        'pan': ('text', 'PAN Number', 'ABCDE1234F'),
        'aadhaar': ('text', 'Aadhaar Number', 'XXXX-XXXX-1234'),
        'party_a_pan': ('text', 'Party A PAN', 'ABCDE1234F'),
        'party_b_pan': ('text', 'Party B PAN', 'ABCDE1234F'),
        'party_a_aadhaar': ('text', 'Party A Aadhaar', 'XXXX-XXXX-1234'),
        'party_b_aadhaar': ('text', 'Party B Aadhaar', 'XXXX-XXXX-1234'),
        'notary_registration_no': ('text', 'Notary Registration No', 'NOT/12345/2020'),
        'first_complaint_number': ('text', 'First Complaint Number', 'COMP/123'),
        'transaction_id': ('text', 'Transaction ID', 'TXN123456789'),
        'impugned_order_reference': ('text', 'Impugned Order Reference', 'ORDER/2025/123'),
        'article_invoked': ('text', 'Article Invoked', '226'),
        'limitation_article': ('text', 'Limitation Article', '113'),
        'bail_section': ('text', 'Bail Section', '439'),
        'party_a_advocate_enrollment': ('text', 'Party A Advocate Enrollment', 'D/12345/2020'),
        'party_b_advocate_enrollment': ('text', 'Party B Advocate Enrollment', 'D/23456/2018'),
        'defendant_counsel_enrollment_no': ('text', 'Defendant Counsel Enrollment No', 'D/34567/2016'),
        'counsel_enrollment_no': ('text', 'Counsel Enrollment No', 'D/45678/2019'),
        
        # ====================================================================
        # TEXT FIELDS - NAMES (70+ name fields)
        # ====================================================================
        'name': ('text', 'Full Name', 'Enter full name'),
        'client_name': ('text', 'Client Name', 'Enter client name'),
        'advocate_name': ('text', 'Advocate Name', 'Enter advocate name'),
        'deponent_name': ('text', 'Deponent Name', 'Enter deponent name'),
        'petitioner_name': ('text', 'Petitioner Name', 'Enter petitioner name'),
        'respondent_name': ('text', 'Respondent Name', 'Enter respondent name'),
        'respondent_1_name': ('text', 'Respondent 1 Name', 'Enter respondent 1 name'),
        'respondent_2_name': ('text', 'Respondent 2 Name', 'Enter respondent 2 name'),
        'respondent_3_name': ('text', 'Respondent 3 Name', 'Enter respondent 3 name'),
        'applicant_name': ('text', 'Applicant Name', 'Enter applicant name'),
        'plaintiff_name': ('text', 'Plaintiff Name', 'Enter plaintiff name'),
        'defendant_name': ('text', 'Defendant Name', 'Enter defendant name'),
        'landlord_name': ('text', 'Landlord Name', 'Enter landlord name'),
        'tenant_name': ('text', 'Tenant Name', 'Enter tenant name'),
        'lender_name': ('text', 'Lender Name', 'Enter lender name'),
        'borrower_name': ('text', 'Borrower Name', 'Enter borrower name'),
        'principal_name': ('text', 'Principal Name', 'Enter principal name'),
        'attorney_name': ('text', 'Attorney Name', 'Enter attorney name'),
        'drawer_name': ('text', 'Drawer Name', 'Enter drawer name'),
        'payee_name': ('text', 'Payee Name', 'Enter payee name'),
        'defamer_name': ('text', 'Defamer Name', 'Enter defamer name'),
        'complainant_name': ('text', 'Complainant Name', 'Enter complainant name'),
        'opposite_party_name': ('text', 'Opposite Party Name', 'Enter opposite party name'),
        'recipient_name': ('text', 'Recipient Name', 'Enter recipient name'),
        'witness_1_name': ('text', 'Witness 1 Name', 'Enter witness name'),
        'witness_2_name': ('text', 'Witness 2 Name', 'Enter witness name'),
        'surety_1_name': ('text', 'Surety 1 Name', 'Enter surety name'),
        'surety_2_name': ('text', 'Surety 2 Name', 'Enter surety name'),
        'party_a_name': ('text', 'Party A Name', 'Enter party A name'),
        'party_b_name': ('text', 'Party B Name', 'Enter party B name'),
        'party_first_name': ('text', 'First Party Name', 'Enter first party name'),
        'party_second_name': ('text', 'Second Party Name', 'Enter second party name'),
        'opponent_name': ('text', 'Opponent Name', 'Enter opponent name'),
        'complainant_name': ('text', 'Complainant Name', 'Enter complainant name'),
        'state_name': ('text', 'State Name', 'Enter state name'),
        'police_station_name': ('text', 'Police Station Name', 'Enter PS name'),
        'bank_name': ('text', 'Bank Name', 'Enter bank name'),
        'presentation_bank': ('text', 'Presentation Bank', 'Enter bank name'),
        'payee_bank_name': ('text', 'Payee Bank Name', 'Enter bank name'),
        'jail_name': ('text', 'Jail Name', 'Enter jail name'),
        'platform_name': ('text', 'Platform Name', 'Enter platform name'),
        'court_name': ('text', 'Court Name', 'Enter court name'),
        'employer_name': ('text', 'Employer Name', 'Enter employer name'),
        'arresting_officer': ('text', 'Arresting Officer', 'Enter officer name'),
        'notary_name': ('text', 'Notary Name', 'Enter notary name'),
        'counsel_name': ('text', 'Counsel Name', 'Enter counsel name'),
        'defendant_counsel_name': ('text', 'Defendant Counsel Name', 'Enter counsel name'),
        'party_a_advocate_name': ('text', 'Party A Advocate Name', 'Enter advocate name'),
        'party_b_advocate_name': ('text', 'Party B Advocate Name', 'Enter advocate name'),
        'payee_account_name': ('text', 'Payee Account Name', 'Enter account holder name'),
        'issuing_authority': ('text', 'Issuing Authority', 'Enter authority name'),
        
        # ====================================================================
        # TEXT FIELDS - PARENTAGE (30+ fields)
        # ====================================================================
        'parentage': ('text', 'Father\'s/Mother\'s Name', 'S/o or D/o'),
        'deponent_parentage': ('text', 'Deponent\'s Parentage', 'S/o or D/o'),
        'client_parentage': ('text', 'Client\'s Parentage', 'S/o or D/o'),
        'applicant_parentage': ('text', 'Applicant\'s Parentage', 'S/o or D/o'),
        'petitioner_parentage': ('text', 'Petitioner\'s Parentage', 'S/o or D/o'),
        'landlord_parentage': ('text', 'Landlord\'s Parentage', 'S/o or D/o'),
        'tenant_parentage': ('text', 'Tenant\'s Parentage', 'S/o or D/o'),
        'lender_parentage': ('text', 'Lender\'s Parentage', 'S/o or D/o'),
        'borrower_parentage': ('text', 'Borrower\'s Parentage', 'S/o or D/o'),
        'principal_parentage': ('text', 'Principal\'s Parentage', 'S/o or D/o'),
        'attorney_parentage': ('text', 'Attorney\'s Parentage', 'S/o or D/o'),
        'party_a_parentage': ('text', 'Party A Parentage', 'S/o or D/o'),
        'party_b_parentage': ('text', 'Party B Parentage', 'S/o or D/o'),
        'party_first_parentage': ('text', 'First Party Parentage', 'S/o or D/o'),
        'party_second_parentage': ('text', 'Second Party Parentage', 'S/o or D/o'),
        'opponent_parentage': ('text', 'Opponent\'s Parentage', 'S/o or D/o'),
        
        # ====================================================================
        # TEXT FIELDS - PLACES & LOCATIONS (30+ fields)
        # ====================================================================
        'place': ('text', 'Place', 'Enter place'),
        'verification_place': ('text', 'Verification Place', 'Enter place'),
        'filing_place': ('text', 'Filing Place', 'Enter place'),
        'notice_place': ('text', 'Notice Place', 'Enter place'),
        'execution_place': ('text', 'Execution Place', 'Enter place'),
        'agreement_place': ('text', 'Agreement Place', 'Enter place'),
        'jurisdiction_place': ('text', 'Jurisdiction Place', 'Enter city'),
        'jurisdiction_city': ('text', 'Jurisdiction City', 'Enter city'),
        'jurisdiction_area': ('text', 'Jurisdiction Area', 'Enter area'),
        'arrest_place': ('text', 'Arrest Place', 'Enter place'),
        'court_location': ('text', 'Court Location', 'Enter location'),
        'court_bench': ('text', 'Court Bench', 'Enter bench name'),
        'bank_branch': ('text', 'Bank Branch', 'Enter branch name'),
        'presentation_branch': ('text', 'Presentation Branch', 'Enter branch name'),
        'payee_branch': ('text', 'Payee Branch', 'Enter branch name'),
        'commission_location': ('text', 'Commission Location', 'Enter location'),
        'payment_city': ('text', 'Payment City', 'Enter city'),
        
        # ====================================================================
        # TEXT FIELDS - DESIGNATIONS & TITLES (20+ fields)
        # ====================================================================
        'designation': ('text', 'Designation', 'Enter designation'),
        'court_designation': ('text', 'Court Designation', 'Hon\'ble Judge'),
        'client_designation': ('text', 'Client Designation', 'Enter designation'),
        'drawer_designation': ('text', 'Drawer Designation', 'Enter designation'),
        'defamer_designation': ('text', 'Defamer Designation', 'Enter designation'),
        'opposite_party_designation': ('text', 'Opposite Party Designation', 'Enter designation'),
        'respondent_1_designation': ('text', 'Respondent 1 Designation', 'Enter designation'),
        'respondent_2_designation': ('text', 'Respondent 2 Designation', 'Enter designation'),
        'respondent_3_designation': ('text', 'Respondent 3 Designation', 'Enter designation'),
        'party_a_designation_in_case': ('text', 'Party A Designation in Case', 'Plaintiff/Defendant'),
        'party_b_designation_in_case': ('text', 'Party B Designation in Case', 'Plaintiff/Defendant'),
        'petitioner_occupation': ('text', 'Petitioner Occupation', 'Enter occupation'),
        'occupation': ('text', 'Occupation', 'Enter occupation'),
        'surety_1_occupation': ('text', 'Surety 1 Occupation', 'Enter occupation'),
        'surety_2_occupation': ('text', 'Surety 2 Occupation', 'Enter occupation'),
        
        # ====================================================================
        # TEXT FIELDS - CASE/LEGAL TYPES (20+ fields)
        # ====================================================================
        'case_type': ('text', 'Case Type', 'Civil Suit/Criminal Case'),
        'case_title': ('text', 'Case Title', 'Enter case title'),
        'case_nature': ('text', 'Case Nature', 'Enter case nature'),
        'writ_type': ('text', 'Writ Type', 'mandamus/certiorari/prohibition'),
        'impugned_document_type': ('text', 'Impugned Document Type', 'Order/Notification'),
        'bail_type': ('text', 'Bail Type', 'anticipatory/regular/interim'),
        'arrest_status': ('text', 'Arrest Status', 'arrested/anticipatory'),
        'employment_status': ('text', 'Employment Status', 'employed/business/student'),
        'investigation_stage': ('text', 'Investigation Stage', 'complete/ongoing'),
        'offence_type': ('text', 'Offence Type', 'bailable/non-bailable'),
        'client_party_type': ('text', 'Client Party Type', 'Plaintiff/Defendant'),
        'opponent_party_type': ('text', 'Opponent Party Type', 'Plaintiff/Defendant'),
        'cheque_purpose_category': ('text', 'Cheque Purpose Category', 'debt/business/advance'),
        'transaction_nature': ('text', 'Transaction Nature', 'goods/services'),
        'complaint_jurisdiction': ('text', 'Complaint Jurisdiction', 'district/state/national'),
        'dishonour_reason': ('text', 'Dishonour Reason', 'Insufficient Funds'),
        'defamation_medium': ('text', 'Defamation Medium', 'newspaper/social_media'),
        'payment_mode': ('text', 'Payment Mode', 'cash/cheque/bank_transfer'),
        'payment_method': ('text', 'Payment Method', 'cash/card/upi'),
        'disbursement_mode': ('text', 'Disbursement Mode', 'cash/cheque/transfer'),
        'repayment_mode': ('text', 'Repayment Mode', 'emi/lumpsum'),
        'payment_frequency': ('text', 'Payment Frequency', 'monthly/quarterly'),
        'interest_calculation_basis': ('text', 'Interest Calculation Basis', 'simple/compound'),
        'rent_due_date': ('text', 'Rent Due Date', '1st/5th/10th'),
        'premises_usage': ('text', 'Premises Usage', 'residential/commercial'),
        'first_complaint_mode': ('text', 'First Complaint Mode', 'email/phone/letter'),
        'second_complaint_mode': ('text', 'Second Complaint Mode', 'email/phone/letter'),
        'petitioner_status': ('text', 'Petitioner Status', 'affected person'),
        'dispute_nature': ('text', 'Dispute Nature', 'Enter dispute nature'),
        'counterclaim_nature': ('text', 'Counter-Claim Nature', 'Enter nature'),
        'payer_party': ('text', 'Payer Party', 'Party A/Party B'),
        'receiver_party': ('text', 'Receiver Party', 'Party A/Party B'),
        
        # ====================================================================
        # TEXT FIELDS - OTHERS (miscellaneous identifiers)
        # ====================================================================
        'subject_matter': ('text', 'Subject Matter', 'Enter subject matter'),
        'petition_subject': ('text', 'Petition Subject', 'Enter petition subject'),
        'dispute_subject_matter': ('text', 'Dispute Subject Matter', 'Enter dispute subject'),
        'sections_charged': ('text', 'Sections Charged', 'Enter IPC sections'),
        'punishment_term': ('text', 'Punishment Term', 'less than 3 years'),
        'attendance_frequency': ('text', 'Attendance Frequency', 'weekly/monthly'),
        'character_certificate_authority': ('text', 'Certificate Authority', 'Enter authority'),
        'fir_knowledge_source': ('text', 'FIR Knowledge Source', 'police/complaint'),
        'advocate_court': ('text', 'Advocate Court', 'Enter court name'),
        'business_nature': ('text', 'Business Nature', 'Enter business type'),
        'education_details': ('text', 'Education Details', 'Enter education'),
        'employment_details': ('text', 'Employment Details', 'Enter employment'),
        'family_details': ('text', 'Family Details', 'wife and 2 children'),
        'petitioner_description': ('text', 'Petitioner Description', 'law-abiding citizen'),
        'client_reputation_description': ('text', 'Client Reputation', 'reputed professional'),
        'consideration_for': ('text', 'Consideration For', 'Enter consideration'),
        'cheque_purpose': ('text', 'Cheque Purpose', 'loan repayment'),
        'loan_purpose': ('text', 'Loan Purpose', 'business expansion'),
        'advance_purpose': ('text', 'Advance Purpose', 'Enter purpose'),
        'custom_cheque_purpose': ('text', 'Custom Cheque Purpose', 'Enter purpose'),
        'goods_services_description': ('text', 'Goods/Services Description', 'Enter description'),
        
        # ====================================================================
        # AMOUNT IN WORDS (15+ fields)
        # ====================================================================
        'cheque_amount_words': ('text', 'Cheque Amount in Words', 'Fifty Thousand Only'),
        'loan_amount_words': ('text', 'Loan Amount in Words', 'One Lakh Only'),
        'settlement_amount_words': ('text', 'Settlement Amount in Words', 'One Lakh Only'),
        'compensation_amount_words': ('text', 'Compensation Amount in Words', 'Fifty Thousand Only'),
        'bail_amount_words': ('text', 'Bail Amount in Words', 'Fifty Thousand Only'),
        'monthly_rent_words': ('text', 'Monthly Rent in Words', 'Fifteen Thousand Only'),
        'security_deposit_words': ('text', 'Security Deposit in Words', 'Thirty Thousand Only'),
        'contract_amount_words': ('text', 'Contract Amount in Words', 'Enter amount in words'),
        'total_amount_payable_words': ('text', 'Total Amount in Words', 'Enter amount in words'),
        'transaction_amount_words': ('text', 'Transaction Amount in Words', 'Enter amount in words'),
        'counterclaim_amount_words': ('text', 'Counter-Claim Amount in Words', 'Enter amount in words'),
        'total_loss_amount_words': ('text', 'Total Loss Amount in Words', 'Enter amount in words'),
        'compensation_claimed_words': ('text', 'Compensation Claimed in Words', 'Enter amount in words'),
        
        # ====================================================================
        # TEXTAREA FIELDS - ADDRESSES (30+ address fields)
        # ====================================================================
        'address': ('textarea', 'Full Address', 'Enter complete address...'),
        'client_address': ('textarea', 'Client Address', 'Enter complete address...'),
        'deponent_address': ('textarea', 'Deponent Address', 'Enter complete address...'),
        'applicant_address': ('textarea', 'Applicant Address', 'Enter complete address...'),
        'petitioner_address': ('textarea', 'Petitioner Address', 'Enter complete address...'),
        'plaintiff_address': ('textarea', 'Plaintiff Address', 'Enter complete address...'),
        'defendant_address': ('textarea', 'Defendant Address', 'Enter complete address...'),
        'landlord_address': ('textarea', 'Landlord Address', 'Enter complete address...'),
        'tenant_current_address': ('textarea', 'Tenant Current Address', 'Enter complete address...'),
        'property_address': ('textarea', 'Property Address', 'Enter complete address...'),
        'lender_address': ('textarea', 'Lender Address', 'Enter complete address...'),
        'borrower_address': ('textarea', 'Borrower Address', 'Enter complete address...'),
        'principal_address': ('textarea', 'Principal Address', 'Enter complete address...'),
        'attorney_address': ('textarea', 'Attorney Address', 'Enter complete address...'),
        'party_a_address': ('textarea', 'Party A Address', 'Enter complete address...'),
        'party_b_address': ('textarea', 'Party B Address', 'Enter complete address...'),
        'party_first_address': ('textarea', 'First Party Address', 'Enter complete address...'),
        'party_second_address': ('textarea', 'Second Party Address', 'Enter complete address...'),
        'payee_address': ('textarea', 'Payee Address', 'Enter complete address...'),
        'complainant_address': ('textarea', 'Complainant Address', 'Enter complete address...'),
        'opponent_address': ('textarea', 'Opponent Address', 'Enter complete address...'),
        'police_station_address': ('textarea', 'Police Station Address', 'Enter complete address...'),
        'advocate_chamber_address': ('textarea', 'Advocate Chamber Address', 'Enter chamber address...'),
        'respondent_1_address': ('textarea', 'Respondent 1 Address', 'Enter complete address...'),
        'respondent_2_address': ('textarea', 'Respondent 2 Address', 'Enter complete address...'),
        'respondent_3_address': ('textarea', 'Respondent 3 Address', 'Enter complete address...'),
        'witness_1_address': ('textarea', 'Witness 1 Address', 'Enter witness address...'),
        'witness_2_address': ('textarea', 'Witness 2 Address', 'Enter witness address...'),
        'surety_1_address': ('textarea', 'Surety 1 Address', 'Enter surety address...'),
        'surety_2_address': ('textarea', 'Surety 2 Address', 'Enter surety address...'),
        'surety_1_property': ('textarea', 'Surety 1 Property', 'Enter property details...'),
        'surety_2_property': ('textarea', 'Surety 2 Property', 'Enter property details...'),
        
        # Address components
        'recipient_address_line1': ('text', 'Recipient Address Line 1', 'Enter address line 1'),
        'recipient_address_line2': ('text', 'Recipient Address Line 2', 'Enter address line 2'),
        'recipient_city': ('text', 'Recipient City', 'Enter city'),
        'recipient_state': ('text', 'Recipient State', 'Enter state'),
        'recipient_pincode': ('number', 'Recipient PIN Code', '110001'),
        'drawer_address_line1': ('text', 'Drawer Address Line 1', 'Enter address line 1'),
        'drawer_address_line2': ('text', 'Drawer Address Line 2', 'Enter address line 2'),
        'drawer_city': ('text', 'Drawer City', 'Enter city'),
        'drawer_state': ('text', 'Drawer State', 'Enter state'),
        'drawer_pincode': ('number', 'Drawer PIN Code', '110001'),
        'defamer_address_line1': ('text', 'Defamer Address Line 1', 'Enter address line 1'),
        'defamer_address_line2': ('text', 'Defamer Address Line 2', 'Enter address line 2'),
        'defamer_city': ('text', 'Defamer City', 'Enter city'),
        'defamer_state': ('text', 'Defamer State', 'Enter state'),
        'defamer_pincode': ('number', 'Defamer PIN Code', '110001'),
        'opposite_party_address_line1': ('text', 'Opposite Party Address Line 1', 'Enter address line 1'),
        'opposite_party_address_line2': ('text', 'Opposite Party Address Line 2', 'Enter address line 2'),
        'opposite_party_city': ('text', 'Opposite Party City', 'Enter city'),
        'opposite_party_state': ('text', 'Opposite Party State', 'Enter state'),
        'opposite_party_pincode': ('number', 'Opposite Party PIN Code', '110001'),
        
        # ====================================================================
        # LARGE TEXTAREA FIELDS - LEGAL CONTENT (100+ fields)
        # ====================================================================
        'facts': ('textarea', 'Facts', 'Enter detailed facts...'),
        'case_facts': ('textarea', 'Case Facts', 'Enter case facts...'),
        'facts_of_case': ('textarea', 'Facts of Case', 'Enter facts of case...'),
        'brief_facts': ('textarea', 'Brief Facts', 'Enter brief facts...'),
        'case_brief_facts': ('textarea', 'Case Brief Facts', 'Enter brief facts...'),
        'allegations': ('textarea', 'Allegations', 'Enter allegations...'),
        'demands': ('textarea', 'Demands', 'List your demands...'),
        'grounds': ('textarea', 'Grounds', 'State legal grounds...'),
        'prayer': ('textarea', 'Prayer', 'State relief sought...'),
        'objection': ('textarea', 'Objection', 'State objection details...'),
        'reply': ('textarea', 'Reply', 'Enter paragraph reply...'),
        'description': ('textarea', 'Description', 'Enter description...'),
        'details': ('textarea', 'Details', 'Enter details...'),
        
        # Bail Application specific
        'nature_of_allegations': ('textarea', 'Nature of Allegations', 'Describe allegations...'),
        'role_attributed': ('textarea', 'Role Attributed', 'Describe role...'),
        'false_implication_reason': ('textarea', 'False Implication Reason', 'Explain reason...'),
        'false_implication_details': ('textarea', 'False Implication Details', 'Enter details...'),
        'prima_facie_arguments': ('textarea', 'Prima Facie Arguments', 'Enter arguments...'),
        'apprehension_reasons': ('textarea', 'Apprehension Reasons', 'Enter reasons...'),
        'medical_condition_details': ('textarea', 'Medical Condition Details', 'Enter details...'),
        'socio_economic_background': ('textarea', 'Socio-Economic Background', 'Enter background...'),
        'investigation_completion_facts': ('textarea', 'Investigation Completion Facts', 'Enter facts...'),
        'co_accused_details': ('textarea', 'Co-Accused Details', 'Enter details...'),
        'weak_prosecution_reasons': ('textarea', 'Weak Prosecution Reasons', 'Enter reasons...'),
        'supporting_documents_list': ('textarea', 'Supporting Documents List', 'List documents...'),
        'character_certificate_details': ('textarea', 'Character Certificate Details', 'Enter details...'),
        'prima_facie_submission': ('textarea', 'Prima Facie Submission', 'Enter submission...'),
        'tampering_submission': ('textarea', 'Tampering Submission', 'Enter submission...'),
        'flight_risk_submission': ('textarea', 'Flight Risk Submission', 'Enter submission...'),
        'additional_case_law': ('textarea', 'Additional Case Law', 'Enter case law...'),
        'additional_conditions': ('textarea', 'Additional Conditions', 'Enter conditions...'),
        'additional_document_1': ('text', 'Additional Document 1', 'Enter document name'),
        'additional_document_2': ('text', 'Additional Document 2', 'Enter document name'),
        'case_synopsis': ('textarea', 'Case Synopsis', 'Enter synopsis...'),
        'additional_case_citations': ('textarea', 'Additional Case Citations', 'Enter citations...'),
        'police_custody_dates': ('text', 'Police Custody Dates', 'DD/MM/YYYY to DD/MM/YYYY'),
        'applicant_category_details': ('textarea', 'Applicant Category Details', 'Enter details...'),
        
        # Cheque Bounce Notice specific
        'debt_liability_description': ('textarea', 'Debt Liability Description', 'Describe debt...'),
        'supporting_documents': ('textarea', 'Supporting Documents', 'List documents...'),
        'additional_evidence': ('textarea', 'Additional Evidence', 'Enter evidence...'),
        'additional_documents': ('textarea', 'Additional Documents', 'List documents...'),
        
        # Defamation Notice specific
        'defamatory_content': ('textarea', 'Defamatory Content', 'Enter defamatory statement...'),
        'publication_reach': ('text', 'Publication Reach', 'published on social media'),
        'harm_description': ('textarea', 'Harm Description', 'Describe harm caused...'),
        'truth_of_matter': ('textarea', 'Truth of Matter', 'Explain the truth...'),
        'malicious_intent_evidence': ('textarea', 'Malicious Intent Evidence', 'Provide evidence...'),
        'suggested_apology_text': ('textarea', 'Suggested Apology Text', 'Enter apology text...'),
        'additional_case_laws': ('textarea', 'Additional Case Laws', 'Enter case laws...'),
        'evidence_list': ('textarea', 'Evidence List', 'List evidence items...'),
        'additional_service_mode': ('text', 'Additional Service Mode', 'WhatsApp/Courier'),
        'employment_impact': ('textarea', 'Employment Impact', 'Describe impact...'),
        'business_loss': ('text', 'Business Loss', 'Yes/No'),
        'medical_certificate': ('text', 'Medical Certificate', 'Yes/No'),
        'business_documents': ('text', 'Business Documents', 'Yes/No'),
        
        # Consumer Complaint specific
        'product_service_description': ('textarea', 'Product/Service Description', 'Describe product/service...'),
        'deficiency_description': ('textarea', 'Deficiency Description', 'Describe deficiency...'),
        'defect_1': ('textarea', 'Defect 1', 'Describe first defect...'),
        'defect_2': ('textarea', 'Defect 2', 'Describe second defect...'),
        'defect_3': ('textarea', 'Defect 3', 'Describe third defect...'),
        'additional_defects': ('textarea', 'Additional Defects', 'List additional defects...'),
        'first_complaint_response': ('textarea', 'First Complaint Response', 'Enter response...'),
        'second_complaint_response': ('textarea', 'Second Complaint Response', 'Enter response...'),
        'additional_complaints': ('textarea', 'Additional Complaints', 'List complaints...'),
        'unfair_trade_practice_description': ('textarea', 'Unfair Trade Practice Description', 'Describe practice...'),
        'other_unfair_practices': ('textarea', 'Other Unfair Practices', 'List practices...'),
        'right_to_safety_violation': ('textarea', 'Right to Safety Violation', 'Explain violation...'),
        'right_to_information_violation': ('textarea', 'Right to Information Violation', 'Explain violation...'),
        'right_to_choose_violation': ('textarea', 'Right to Choose Violation', 'Explain violation...'),
        'right_to_be_heard_violation': ('textarea', 'Right to be Heard Violation', 'Explain violation...'),
        'right_to_redressal_violation': ('textarea', 'Right to Redressal Violation', 'Explain violation...'),
        'right_to_education_violation': ('textarea', 'Right to Education Violation', 'Explain violation...'),
        'financial_loss_details': ('textarea', 'Financial Loss Details', 'Enter details...'),
        'impact_description': ('textarea', 'Impact Description', 'Describe impact...'),
        'primary_demand': ('textarea', 'Primary Demand', 'Enter demand...'),
        'alternative_relief': ('textarea', 'Alternative Relief', 'Enter alternative...'),
        'medical_documents': ('text', 'Medical Documents', 'Yes/No'),
        'photographs': ('text', 'Photographs', 'Yes/No'),
        'correspondence': ('text', 'Correspondence', 'Yes/No'),
        
        # Settlement Deed specific
        'dispute_background': ('textarea', 'Dispute Background', 'Enter dispute background...'),
        'agreed_facts': ('textarea', 'Agreed Facts', 'Enter agreed facts...'),
        'payment_terms': ('textarea', 'Payment Terms', 'Enter payment terms...'),
        'payment_schedule': ('textarea', 'Payment Schedule', 'Enter payment schedule...'),
        'property_settlement_details': ('textarea', 'Property Settlement Details', 'Enter property details...'),
        'other_considerations': ('textarea', 'Other Considerations', 'Enter considerations...'),
        'specific_release_matters': ('textarea', 'Specific Release Matters', 'Enter matters...'),
        'cost_sharing': ('textarea', 'Cost Sharing', 'Enter cost sharing...'),
        'party_a_representations': ('textarea', 'Party A Representations', 'Enter representations...'),
        'party_b_representations': ('textarea', 'Party B Representations', 'Enter representations...'),
        'confidentiality_exceptions': ('textarea', 'Confidentiality Exceptions', 'Enter exceptions...'),
        'indemnity_provisions': ('textarea', 'Indemnity Provisions', 'Enter provisions...'),
        'additional_default_events': ('textarea', 'Additional Default Events', 'Enter events...'),
        'other_remedies': ('textarea', 'Other Remedies', 'Enter remedies...'),
        'arbitration_clause': ('textarea', 'Arbitration Clause', 'Enter arbitration clause...'),
        'annexures': ('textarea', 'Annexures', 'List annexures...'),
        'court_case_details': ('text', 'Court Case Details', 'Yes/No'),
        
        # Writ Petition specific
        'impugned_order_contents': ('textarea', 'Impugned Order Contents', 'Enter order contents...'),
        'locus_standi_grounds': ('textarea', 'Locus Standi Grounds', 'Enter grounds...'),
        'affected_public_description': ('textarea', 'Affected Public Description', 'Describe public...'),
        'cause_of_action_event_3': ('textarea', 'Cause of Action Event 3', 'Describe event...'),
        'additional_cause_of_action': ('textarea', 'Additional Cause of Action', 'Enter additional...'),
        'article_14_violation': ('textarea', 'Article 14 Violation', 'Explain violation...'),
        'article_19_violation': ('textarea', 'Article 19 Violation', 'Explain violation...'),
        'freedom_of_speech': ('text', 'Freedom of Speech', 'Yes/No'),
        'freedom_of_speech_violation': ('textarea', 'Freedom of Speech Violation', 'Explain violation...'),
        'freedom_of_assembly': ('text', 'Freedom of Assembly', 'Yes/No'),
        'freedom_of_assembly_violation': ('textarea', 'Freedom of Assembly Violation', 'Explain violation...'),
        'freedom_of_association': ('text', 'Freedom of Association', 'Yes/No'),
        'freedom_of_association_violation': ('textarea', 'Freedom of Association Violation', 'Explain violation...'),
        'freedom_of_movement': ('text', 'Freedom of Movement', 'Yes/No'),
        'freedom_of_movement_violation': ('textarea', 'Freedom of Movement Violation', 'Explain violation...'),
        'freedom_of_residence': ('text', 'Freedom of Residence', 'Yes/No'),
        'freedom_of_residence_violation': ('textarea', 'Freedom of Residence Violation', 'Explain violation...'),
        'freedom_of_profession': ('text', 'Freedom of Profession', 'Yes/No'),
        'article_21_violation': ('textarea', 'Article 21 Violation', 'Explain violation...'),
        'other_article_21_rights': ('textarea', 'Other Article 21 Rights', 'Enter rights...'),
        'other_fundamental_rights': ('text', 'Other Fundamental Rights', 'Yes/No'),
        'other_fundamental_rights_violation': ('textarea', 'Other Fundamental Rights Violation', 'Explain violation...'),
        'natural_justice_hearing': ('textarea', 'Natural Justice - Hearing', 'Explain violation...'),
        'natural_justice_bias': ('textarea', 'Natural Justice - Bias', 'Explain bias...'),
        'reasoned_order_violation': ('textarea', 'Reasoned Order Violation', 'Explain violation...'),
        'ultra_vires_specific_grounds': ('textarea', 'Ultra Vires Specific Grounds', 'Enter grounds...'),
        'arbitrariness_grounds': ('textarea', 'Arbitrariness Grounds', 'Explain arbitrariness...'),
        'mala_fide_grounds': ('textarea', 'Mala Fide Grounds', 'Explain mala fide...'),
        'statutory_violations': ('textarea', 'Statutory Violations', 'Enter violations...'),
        'procedural_irregularities': ('textarea', 'Procedural Irregularities', 'Enter irregularities...'),
        'non_application_of_mind': ('textarea', 'Non-Application of Mind', 'Explain...'),
        'perversity_grounds': ('textarea', 'Perversity Grounds', 'Enter grounds...'),
        'additional_grounds': ('textarea', 'Additional Grounds', 'Enter grounds...'),
        'alternative_remedy_exhausted': ('text', 'Alternative Remedy Exhausted', 'Yes/No'),
        'alternative_remedies_exhausted': ('textarea', 'Alternative Remedies Exhausted', 'List remedies...'),
        'no_alternative_remedy_reasons': ('textarea', 'No Alternative Remedy Reasons', 'Explain reasons...'),
        'delay_explanation': ('textarea', 'Delay Explanation', 'Explain delay...'),
        'balance_of_convenience': ('textarea', 'Balance of Convenience', 'Explain balance...'),
        'case_citation_1': ('text', 'Case Citation 1', 'Enter citation'),
        'legal_principle_1': ('textarea', 'Legal Principle 1', 'Enter principle...'),
        'case_citation_2': ('text', 'Case Citation 2', 'Enter citation'),
        'legal_principle_2': ('textarea', 'Legal Principle 2', 'Enter principle...'),
        'case_citation_3': ('text', 'Case Citation 3', 'Enter citation'),
        'legal_principle_3': ('textarea', 'Legal Principle 3', 'Enter principle...'),
        'additional_citations': ('textarea', 'Additional Citations', 'Enter citations...'),
        'public_interest_description': ('textarea', 'Public Interest Description', 'Describe public interest...'),
        'interim_relief_2': ('textarea', 'Interim Relief 2', 'Enter relief...'),
        'interim_relief_3': ('textarea', 'Interim Relief 3', 'Enter relief...'),
        'main_prayer': ('textarea', 'Main Prayer', 'Enter main prayer...'),
        'consequential_relief': ('textarea', 'Consequential Relief', 'Enter relief...'),
        'interim_prayer_2': ('textarea', 'Interim Prayer 2', 'Enter prayer...'),
        'document_2': ('text', 'Document 2', 'Enter document name'),
        'document_3': ('text', 'Document 3', 'Enter document name'),
        'list_of_dates': ('textarea', 'List of Dates', 'Enter chronological dates...'),
        'additional_respondents': ('textarea', 'Additional Respondents', 'List respondents...'),
        'public_interest': ('text', 'Public Interest', 'Yes/No'),
        
        # Written Statement specific
        'jurisdiction_objection': ('textarea', 'Jurisdiction Objection', 'Enter objection...'),
        'cause_of_action_objection': ('textarea', 'Cause of Action Objection', 'Enter objection...'),
        'limitation_objection': ('textarea', 'Limitation Objection', 'Enter objection...'),
        'valuation_objection': ('textarea', 'Valuation Objection', 'Enter objection...'),
        'party_objection': ('textarea', 'Party Objection', 'Enter objection...'),
        'res_judicata': ('text', 'Res Judicata', 'Yes/No'),
        'res_judicata_details': ('textarea', 'Res Judicata Details', 'Enter details...'),
        'previous_case_details': ('textarea', 'Previous Case Details', 'Enter details...'),
        'adr_objection': ('text', 'ADR Objection', 'Yes/No'),
        'adr_agreement_date': ('date', 'ADR Agreement Date', 'YYYY-MM-DD'),
        'adr_clause_details': ('textarea', 'ADR Clause Details', 'Enter clause...'),
        'para_1_reply': ('textarea', 'Reply to Para 1', 'Enter reply...'),
        'para_2_reply': ('textarea', 'Reply to Para 2', 'Enter reply...'),
        'para_3_reply': ('textarea', 'Reply to Para 3', 'Enter reply...'),
        'para_4_reply': ('textarea', 'Reply to Para 4', 'Enter reply...'),
        'para_5_reply': ('textarea', 'Reply to Para 5', 'Enter reply...'),
        'para_6_reply': ('textarea', 'Reply to Para 6', 'Enter reply...'),
        'additional_paras': ('textarea', 'Additional Paragraphs', 'Enter additional replies...'),
        'defendant_version_para_1': ('textarea', 'Defendant Version - Para 1', 'Enter paragraph...'),
        'defendant_version_para_2': ('textarea', 'Defendant Version - Para 2', 'Enter paragraph...'),
        'defendant_version_para_3': ('textarea', 'Defendant Version - Para 3', 'Enter paragraph...'),
        'defendant_version_para_4': ('textarea', 'Defendant Version - Para 4', 'Enter paragraph...'),
        'defendant_version_para_5': ('textarea', 'Defendant Version - Para 5', 'Enter paragraph...'),
        'additional_defendant_facts': ('textarea', 'Additional Defendant Facts', 'Enter facts...'),
        'no_cause_of_action_details': ('textarea', 'No Cause of Action Details', 'Enter details...'),
        'plaintiff_conduct_details': ('textarea', 'Plaintiff Conduct Details', 'Enter details...'),
        'documents_list': ('textarea', 'Documents List', 'List documents...'),
        'legal_ground_1': ('textarea', 'Legal Ground 1', 'Enter ground...'),
        'legal_ground_2': ('textarea', 'Legal Ground 2', 'Enter ground...'),
        'legal_ground_3': ('textarea', 'Legal Ground 3', 'Enter ground...'),
        'additional_legal_grounds': ('textarea', 'Additional Legal Grounds', 'Enter grounds...'),
        'estoppel_ground': ('text', 'Estoppel Ground', 'Yes/No'),
        'estoppel_details': ('textarea', 'Estoppel Details', 'Enter details...'),
        'waiver_ground': ('text', 'Waiver Ground', 'Yes/No'),
        'waiver_details': ('textarea', 'Waiver Details', 'Enter details...'),
        'counterclaim': ('text', 'Counter-Claim', 'Yes/No'),
        'counterclaim_facts': ('textarea', 'Counter-Claim Facts', 'Enter facts...'),
        'counterclaim_relief': ('textarea', 'Counter-Claim Relief', 'Enter relief sought...'),
        'prayer_point_b': ('textarea', 'Prayer Point B', 'Enter prayer...'),
        'document_1': ('text', 'Document 1', 'Enter document name'),
        'document_4': ('text', 'Document 4', 'Enter document name'),
        'document_5': ('text', 'Document 5', 'Enter document name'),
        'admitted_paragraphs': ('text', 'Admitted Paragraphs', '1, 2, 3'),
        'denied_paragraphs': ('text', 'Denied Paragraphs', '4, 5, 6'),
        'not_admitted_paragraphs': ('text', 'Not Admitted Paragraphs', '7, 8'),
        'case_law_1': ('text', 'Case Law 1', 'Enter case citation'),
        'case_law_2': ('text', 'Case Law 2', 'Enter case citation'),
        'case_law_3': ('text', 'Case Law 3', 'Enter case citation'),
        
        # Loan Agreement specific
        'repayment_terms': ('textarea', 'Repayment Terms', 'Enter repayment terms...'),
        'prepayment_terms': ('textarea', 'Prepayment Terms', 'Enter prepayment terms...'),
        'security_details': ('textarea', 'Security/Collateral Details', 'Enter security details...'),
        'additional_warranties': ('textarea', 'Additional Warranties', 'Enter warranties...'),
        'lender_bank_details': ('textarea', 'Lender Bank Details', 'Account Name:\nAccount No:\nIFSC:'),
        'lender_age': ('number', 'Lender Age', '45'),
        'borrower_age': ('number', 'Borrower Age', '35'),
        
        # Contract Agreement specific
        'scope_of_work': ('textarea', 'Scope of Work', 'Enter scope of work...'),
        'obligations_first_party': ('textarea', 'Obligations of First Party', 'Enter obligations...'),
        'obligations_second_party': ('textarea', 'Obligations of Second Party', 'Enter obligations...'),
        'recital_a': ('textarea', 'Recital A', 'Enter recital A...'),
        'recital_b': ('textarea', 'Recital B', 'Enter recital B...'),
        
        # Rent Agreement specific
        'maintenance_terms': ('textarea', 'Maintenance Terms', 'Enter maintenance terms...'),
        'utilities_terms': ('textarea', 'Utilities Terms', 'Enter utilities terms...'),
        'additional_restrictions': ('textarea', 'Additional Restrictions', 'Enter restrictions...'),
        'lock_in_period_terms': ('textarea', 'Lock-in Period Terms', 'Enter lock-in terms...'),
        'landlord_age': ('number', 'Landlord Age', '50'),
        'tenant_age': ('number', 'Tenant Age', '30'),
        
        # Vakalatnama specific
        'additional_powers': ('textarea', 'Additional Powers', 'Enter additional powers...'),
        'fee_structure': ('textarea', 'Fee Structure', 'Enter fee structure...'),
        'client_age': ('number', 'Client Age', '40'),
        
        # Power of Attorney specific
        'poa_purpose': ('textarea', 'Power of Attorney Purpose', 'Enter purpose...'),
        'powers_granted': ('textarea', 'Powers Granted', 'List powers granted...'),
        'principal_age': ('number', 'Principal Age', '55'),
        'attorney_age': ('number', 'Attorney Age', '45'),
        
        # Other miscellaneous
        'purpose_of_affidavit': ('textarea', 'Purpose of Affidavit', 'Enter purpose...'),
        'applicant_category': ('text', 'Applicant Category', 'woman/child/sick'),
        'libel': ('text', 'Libel', 'Yes/No'),
        'slander': ('text', 'Slander', 'Yes/No'),
        'online_defamation': ('text', 'Online Defamation', 'Yes/No'),
        'unfair_trade_practice': ('text', 'Unfair Trade Practice', 'Yes/No'),
        'property_settlement': ('text', 'Property Settlement', 'Yes/No'),
        'co_accused_bail': ('text', 'Co-Accused Bail', 'Yes/No'),
        'medical_grounds': ('text', 'Medical Grounds', 'Yes/No'),
        'settlement_details': ('textarea', 'Settlement Details', 'Enter settlement details...'),
        'fir_details': ('text', 'FIR Details', 'Yes/No'),
        'apology_required': ('text', 'Apology Required', 'Yes/No'),
        'surety_1_relation': ('text', 'Surety 1 Relation', 'Friend/Relative'),
        'surety_2_relation': ('text', 'Surety 2 Relation', 'Friend/Relative'),
        
        # Auto-generate
        'summary': ('auto-generate', 'AI Summary (Optional)', 'Leave empty for AI generation'),
    }
    
    # Check exact match first
    if field_lower in exact_patterns:
        ftype, desc, placeholder = exact_patterns[field_lower]
        return {'type': ftype, 'description': desc, 'placeholder': placeholder}
    
    # ========================================================================
    # PATTERN MATCHING FOR COMPOUND & DYNAMIC FIELDS
    # ========================================================================
    
    # Numbered fields (respondent_1_name, witness_2_address, etc.)
    numbered_match = re.match(r'(.+?)_(\d+)_(.+)', field_name)
    if numbered_match:
        prefix, num, suffix = numbered_match.groups()
        suffix_lower = suffix.lower()
        
        if suffix_lower == 'name':
            return {'type': 'text', 'description': f'{prefix.replace("_", " ").title()} {num} Name', 'placeholder': f'Enter {prefix} {num} name'}
        elif suffix_lower == 'address':
            return {'type': 'textarea', 'description': f'{prefix.replace("_", " ").title()} {num} Address', 'placeholder': f'Enter {prefix} {num} address'}
        elif suffix_lower == 'contact':
            return {'type': 'tel', 'description': f'{prefix.replace("_", " ").title()} {num} Contact', 'placeholder': '+91-XXXXXXXXXX'}
        elif suffix_lower == 'email':
            return {'type': 'email', 'description': f'{prefix.replace("_", " ").title()} {num} Email', 'placeholder': f'{prefix}{num}@example.com'}
        elif suffix_lower in ['designation', 'occupation', 'relation']:
            return {'type': 'text', 'description': f'{prefix.replace("_", " ").title()} {num} {suffix.title()}', 'placeholder': f'Enter {suffix}'}
        elif suffix_lower == 'property':
            return {'type': 'textarea', 'description': f'{prefix.replace("_", " ").title()} {num} Property', 'placeholder': 'Enter property details'}
    
    # Address components (line1, line2, city, state, pincode)
    if '_address_line' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter address line'}
    if field_lower.endswith('_city'):
        return {'type': 'text', 'description': f'{field_name[:-5].replace("_", " ").title()} City', 'placeholder': 'Enter city'}
    if field_lower.endswith('_state'):
        return {'type': 'text', 'description': f'{field_name[:-6].replace("_", " ").title()} State', 'placeholder': 'Enter state'}
    if field_lower.endswith('_pincode'):
        return {'type': 'number', 'description': f'{field_name[:-8].replace("_", " ").title()} PIN Code', 'placeholder': '110001'}
    
    # Partial suffix matches
    if 'date' in field_lower:
        return {'type': 'date', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'YYYY-MM-DD'}
    if 'email' in field_lower:
        return {'type': 'email', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'email@example.com'}
    if 'phone' in field_lower or 'mobile' in field_lower or 'contact' in field_lower:
        return {'type': 'tel', 'description': field_name.replace('_', ' ').title(), 'placeholder': '+91-XXXXXXXXXX'}
    if 'amount' in field_lower or 'rent' in field_lower or 'deposit' in field_lower or 'fee' in field_lower:
        return {'type': 'number', 'description': field_name.replace('_', ' ').title(), 'placeholder': '10000'}
    if 'age' in field_lower:
        return {'type': 'number', 'description': field_name.replace('_', ' ').title(), 'placeholder': '30'}
    if 'address' in field_lower:
        return {'type': 'textarea', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter complete address...'}
    if 'number' in field_lower or 'no' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter number'}
    if 'name' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter name'}
    if 'parentage' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'S/o or D/o'}
    if 'place' in field_lower or 'location' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter place'}
    
    # Large text patterns
    if any(keyword in field_lower for keyword in ['description', 'details', 'facts', 'grounds', 'allegations', 
                                                    'reply', 'statement', 'arguments', 'para', 'version',
                                                    'objection', 'violation', 'submission', 'reason',
                                                    'explanation', 'background', 'circumstances', 'provision',
                                                    'terms', 'conditions', 'clause', 'evidence', 'relief',
                                                    'prayer', 'observations', 'findings', 'representations']):
        return {'type': 'textarea', 'description': field_name.replace('_', ' ').title(), 'placeholder': f'Enter {field_name.replace("_", " ").lower()}...'}
    
    # Default fallback
    return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': f'Enter {field_name.replace("_", " ").lower()}'}


def get_template_metadata(template_name: str) -> TemplateInfo:
    """Get metadata for a template."""
    if template_name in TEMPLATE_METADATA:
        meta = TEMPLATE_METADATA[template_name]
        return TemplateInfo(name=template_name, **meta)
    
    # Fallback
    display_name = template_name.replace('.j2', '').replace('_', ' ').title()
    return TemplateInfo(
        name=template_name,
        display_name=display_name,
        description=f'Generate a {display_name.lower()} document',
        category='General',
        icon='📄'
    )

# ============================================================================
# API ENDPOINTS
# ============================================================================

@router.get(
    "/generate-document/templates",
    response_model=TemplateListResponse,
    summary="📋 List All Templates",
    description="Get list of all lawyer-specific legal document templates",
    tags=["Document Generation"]
)
async def list_templates():
    """List all available legal document templates."""
    try:
        templates = get_available_templates()
        
        if not templates:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No templates found"
            )
        
        logger.info(f"📋 Returning {len(templates)} templates")
        
        return TemplateListResponse(
            available_templates=templates,
            total_count=len(templates)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error listing templates: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve templates"
        )


@router.get(
    "/generate-document/templates/{template_name}/schema",
    response_model=TemplateSchemaResponse,
    summary="📝 Get Template Schema",
    description="Get field requirements with critical/optional distinction for dynamic form generation",
    tags=["Document Generation"]
)
async def get_template_schema(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["vakalatnama.j2"])
):
    """Get field schema for a template with critical/optional field distinction."""
    try:
        if not jinja_env:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document service not configured"
            )
        
        # Get template variables
        variables = get_template_variables(template_name)
        
        if variables is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Template '{template_name}' not found"
            )
        
        # Get critical fields for this template
        critical_fields_list = get_critical_fields(template_name)
        
        # Build field schemas
        all_fields = []
        optional_fields = []
        supports_ai = False
        
        for var in sorted(variables):
            metadata = infer_field_metadata(var)
            
            # Determine if field is critical (required) or optional
            is_critical = var in critical_fields_list
            
            field = FieldSchema(
                name=var,
                required=is_critical,  # True for critical, False for optional
                field_type=metadata['type'],
                description=metadata['description'],
                placeholder=metadata['placeholder']
            )
            
            if metadata['type'] == 'auto-generate':
                supports_ai = True
            
            if not is_critical and metadata['type'] != 'auto-generate':
                optional_fields.append(var)
            
            all_fields.append(field)
        
        logger.info(
            f"📝 Schema for '{template_name}': "
            f"{len(all_fields)} total fields, "
            f"{len(critical_fields_list)} critical, "
            f"{len(optional_fields)} optional"
        )
        
        return TemplateSchemaResponse(
            template_name=template_name,
            all_fields=all_fields,
            critical_fields=critical_fields_list,
            optional_fields=optional_fields,
            total_fields=len(all_fields),
            supports_auto_generation=supports_ai
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting schema: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve schema for '{template_name}'"
        )


@router.get(
    "/generate-document/templates/{template_name}/info",
    response_model=TemplateDetailResponse,
    summary="ℹ️ Get Template Details",
    description="Get complete template information including metadata and schema",
    tags=["Document Generation"]
)
async def get_template_info(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["cheque_bounce_notice.j2"])
):
    """Get complete template details (metadata + schema)."""
    try:
        schema = await get_template_schema(template_name)
        info = get_template_metadata(template_name)
        
        return TemplateDetailResponse(
            template_info=info,
            schema=schema
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting template info: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve info for '{template_name}'"
        )


@router.post(
    "/generate-document",
    response_model=DocGenResponse,
    summary="✨ Generate Document",
    description="Generate legal document with 2-tier validation (critical fields required, optional fields use placeholders)",
    tags=["Document Generation"]
)
async def generate_doc(request: DocGenRequest):
    """
    Generate a legal document from template.
    
    **2-Tier Validation System:**
    - **Critical Fields (Tier 1)**: Must be provided - generation fails if missing
    - **Optional Fields (Tier 2)**: Can be empty - filled with placeholders like [FIELD NAME]
    
    **Features:**
    - Validates only critical fields (parties, dates, key terms)
    - Auto-fills missing optional fields with placeholders
    - AI summary generation if requested
    - Returns completion percentage and missing fields list
    - Generates partial documents for iterative drafting
    
    **Response includes:**
    - `document_content`: Generated document (with placeholders for missing fields)
    - `status`: "complete" (all fields provided) or "incomplete" (has placeholders)
    - `completion_percentage`: 0-100 indicating document completeness
    - `missing_fields`: List of field names filled with placeholders
    - `warning`: Alert if document needs review before submission
    """
    logger.info(f"📨 Generating '{request.template_name}' with {len(request.data)} fields")
    
    try:
        # Track AI-generated fields
        ai_fields = []
        if request.data.get("summary") in ["auto-generate", "", None]:
            ai_fields.append("summary")
        
        # Generate document (returns dict with metadata)
        result = await generate_document(request.template_name, request.data)
        
        # Check for errors
        if result.get("status") == "error":
            error_msg = result.get("error", "Unknown error")
            logger.error(f"❌ Generation failed: {error_msg}")
            
            # Check if critical fields missing
            if result.get("critical_fields_missing"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "message": error_msg,
                        "critical_fields_missing": result["critical_fields_missing"]
                    }
                )
            
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=error_msg
            )
        
        # Success - log completion status
        status_emoji = "✅" if result["status"] == "complete" else "⚠️"
        logger.info(
            f"{status_emoji} Document generated: {result['status']} "
            f"({result['completion_percentage']}% complete, "
            f"{len(result.get('missing_fields', []))} placeholders)"
        )
        
        return DocGenResponse(
            document_content=result["document_content"],
            status=result["status"],
            template_used=request.template_name,
            completion_percentage=result["completion_percentage"],
            total_fields=result["total_fields"],
            fields_provided=result["fields_provided"],
            missing_fields=result.get("missing_fields", []),
            critical_fields_missing=result.get("critical_fields_missing", []),
            ai_generated_fields=ai_fields,
            warning=result.get("warning")
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during document generation"
        )


@router.get(
    "/generate-document/templates/{template_name}/critical-fields",
    summary="🎯 Get Critical Fields",
    description="Get list of critical fields that must be provided for a template",
    tags=["Document Generation"]
)
async def get_template_critical_fields(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["bail_application.j2"])
):
    """
    Get list of critical (required) fields for a template.
    
    Critical fields must be provided - document generation will fail if they're missing.
    Optional fields can be empty and will be filled with placeholders.
    """
    try:
        critical_fields = get_critical_fields(template_name)
        
        return {
            "template_name": template_name,
            "critical_fields": critical_fields,
            "count": len(critical_fields),
            "note": "These fields must be provided. All other fields are optional and will use placeholders if missing."
        }
        
    except Exception as e:
        logger.error(f"❌ Error getting critical fields: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve critical fields for '{template_name}'"
        )